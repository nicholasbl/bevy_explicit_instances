use bevy::{
    core_pipeline::prepass::{
        AlphaMask3dPrepass, DeferredPrepass, DepthPrepass, MotionVectorPrepass, NormalPrepass,
        Opaque3dPrepass, OpaqueNoLightmap3dBatchSetKey, OpaqueNoLightmap3dBinKey,
    },
    ecs::system::SystemParam,
    material::key::{ErasedMaterialPipelineKey, ErasedMeshPipelineKey},
    pbr::{
        LightEntity, PrepassPipeline, PrepassPipelineSpecializer, SetPrepassViewBindGroup,
        SetPrepassViewEmptyBindGroup, Shadow, ShadowBatchSetKey, ShadowBinKey,
        queue_prepass_material_meshes, queue_shadows,
    },
    render::{
        mesh::allocator::MeshSlabs, sync_world::MainEntityHashMap,
        view::visibility::RenderShadowMapVisibleEntities,
    },
};

use super::*;

pub(super) fn install(app: &mut SubApp) {
    app.init_resource::<SpecializedMeshPipelines<InstanceDepthPipeline>>()
        .init_resource::<QueuedDepth>()
        .add_render_command::<Opaque3dPrepass, DrawInstanceDepth>()
        .add_render_command::<AlphaMask3dPrepass, DrawInstanceDepth>()
        .add_render_command::<Shadow, DrawInstanceDepth>()
        .add_systems(
            Render,
            (
                clear_depth
                    .before(queue_prepass_material_meshes)
                    .before(queue_shadows),
                queue_camera_depth.after(queue_prepass_material_meshes),
                queue_instance_shadows.after(queue_shadows),
            )
                .in_set(RenderSystems::QueueMeshes),
        );
}

type DrawInstanceDepth = (
    SetItemPipeline,
    SetPrepassViewBindGroup<0>,
    SetPrepassViewEmptyBindGroup<1>,
    DrawInstanceMesh,
);

struct InstanceDepthPipeline {
    bevy: PrepassPipelineSpecializer,
    vertex_shader: Handle<Shader>,
}

impl SpecializedMeshPipeline for InstanceDepthPipeline {
    type Key = PipelineKey;

    fn specialize(
        &self,
        key: PipelineKey,
        layout: &MeshVertexBufferLayoutRef,
    ) -> Result<RenderPipelineDescriptor, SpecializedMeshPipelineError> {
        let mut descriptor = self.bevy.specialize(
            ErasedMaterialPipelineKey {
                type_id: TypeId::of::<StandardMaterial>(),
                mesh_key: ErasedMeshPipelineKey::new(key.mesh),
                material_key: self.bevy.properties.material_key.clone(),
            },
            layout,
        )?;
        descriptor.label = Some("explicit instance depth".into());
        descriptor.vertex.shader = self.vertex_shader.clone();
        descriptor.vertex.buffers.push(instance_vertex_layout());
        Ok(descriptor)
    }
}

#[derive(Resource, Default)]
struct QueuedDepth {
    cameras: Vec<(RetainedViewEntity, MainEntity)>,
    shadows: Vec<(RetainedViewEntity, MainEntity)>,
}

fn clear_depth(
    mut queued: ResMut<QueuedDepth>,
    mut opaque: ResMut<ViewBinnedRenderPhases<Opaque3dPrepass>>,
    mut masked: ResMut<ViewBinnedRenderPhases<AlphaMask3dPrepass>>,
    mut shadow: ResMut<ViewBinnedRenderPhases<Shadow>>,
) {
    for (view, entity) in queued.cameras.drain(..) {
        if let Some(phase) = opaque.get_mut(&view) {
            phase.remove(entity);
        }
        if let Some(phase) = masked.get_mut(&view) {
            phase.remove(entity);
        }
    }
    for (view, entity) in queued.shadows.drain(..) {
        if let Some(phase) = shadow.get_mut(&view) {
            phase.remove(entity);
        }
    }
}

#[derive(SystemParam)]
struct DepthPipelines<'w> {
    forward: Res<'w, InstancePipeline>,
    prepass: Res<'w, PrepassPipeline>,
    cache: Res<'w, PipelineCache>,
    pipelines: ResMut<'w, SpecializedMeshPipelines<InstanceDepthPipeline>>,
    meshes: Res<'w, RenderAssets<RenderMesh>>,
    materials: Res<'w, ErasedRenderAssets<PreparedMaterial>>,
    allocator: Res<'w, MeshAllocator>,
}

struct DepthDraw {
    pipeline: CachedRenderPipelineId,
    slabs: MeshSlabs,
    material_group: Option<u32>,
    masked: bool,
}

impl DepthPipelines<'_> {
    fn draw(&mut self, batch: &ExtractedInstances, view_key: MeshPipelineKey) -> Option<DepthDraw> {
        if batch.matrices.is_empty() {
            return None;
        }
        let mesh = self.meshes.get(batch.mesh)?;
        let material = self.materials.get(batch.material.untyped())?;
        let slabs = self.allocator.mesh_slabs(&batch.mesh)?;
        if !supports_batch(mesh, material) {
            return None;
        }
        let alpha = material.properties.alpha_mode;
        // The shared draw command binds the prepared material even for a
        // depth-only variant. A fragment stage is selected by Bevy when needed.
        let mut mesh_key = view_key
            | MeshPipelineKey::from_bits_retain(mesh.key_bits.bits())
            | MeshPipelineKey::DEPTH_PREPASS
            | MeshPipelineKey::PREPASS_READS_MATERIAL;
        mesh_key.set(
            MeshPipelineKey::MAY_DISCARD,
            matches!(alpha, AlphaMode::Mask(_) | AlphaMode::AlphaToCoverage),
        );
        let key = PipelineKey {
            mesh: mesh_key,
            material: material.properties.material_key.to_key(),
            bindless: material.properties.bindless,
        };
        let pipeline = if let Some(pipeline) = self.pipelines.get_pipeline(&key, &mesh.layout) {
            pipeline
        } else {
            let specializer = InstanceDepthPipeline {
                bevy: PrepassPipelineSpecializer {
                    pipeline: self.prepass.clone(),
                    properties: material.properties.clone(),
                },
                vertex_shader: self.forward.vertex_shader.clone(),
            };
            match self
                .pipelines
                .specialize(&self.cache, &specializer, key, &mesh.layout)
            {
                Ok(pipeline) => pipeline,
                Err(error) => {
                    error!("Failed to specialize the explicit instance depth pipeline: {error}");
                    return None;
                }
            }
        };
        Some(DepthDraw {
            pipeline,
            slabs,
            material_group: Some(material.binding.group.0),
            masked: matches!(alpha, AlphaMode::Mask(_)),
        })
    }
}

type DepthOnlyCamera = (
    With<DepthPrepass>,
    Without<NormalPrepass>,
    Without<MotionVectorPrepass>,
    Without<DeferredPrepass>,
);

#[expect(
    clippy::too_many_arguments,
    reason = "the two depth phases share their view and asset traversal"
)]
fn queue_camera_depth(
    mut pipelines: DepthPipelines,
    views: Query<(&ExtractedView, &RenderExtractedVisibleEntities, &Msaa), DepthOnlyCamera>,
    instances: Query<&ExtractedInstances>,
    opaque_draws: Res<DrawFunctions<Opaque3dPrepass>>,
    masked_draws: Res<DrawFunctions<AlphaMask3dPrepass>>,
    mut opaque_phases: ResMut<ViewBinnedRenderPhases<Opaque3dPrepass>>,
    mut masked_phases: ResMut<ViewBinnedRenderPhases<AlphaMask3dPrepass>>,
    mut queued: ResMut<QueuedDepth>,
) {
    let opaque_draw = opaque_draws.read().id::<DrawInstanceDepth>();
    let masked_draw = masked_draws.read().id::<DrawInstanceDepth>();
    for (view, visible, msaa) in &views {
        let view = view.retained_view_entity;
        let (Some(opaque), Some(masked), Some(visible)) = (
            opaque_phases.get_mut(&view),
            masked_phases.get_mut(&view),
            visible.classes.get(&TypeId::of::<InstanceMaterial3d>()),
        ) else {
            continue;
        };
        let key = MeshPipelineKey::from_msaa_samples(msaa.samples());
        for &(entity, main_entity) in &visible.entities {
            let Ok(batch) = instances.get(entity) else {
                continue;
            };
            let Some(draw) = pipelines.draw(batch, key) else {
                continue;
            };
            let batch_key = OpaqueNoLightmap3dBatchSetKey {
                pipeline: draw.pipeline,
                draw_function: if draw.masked {
                    masked_draw
                } else {
                    opaque_draw
                },
                material_bind_group_index: draw.material_group,
                slabs: draw.slabs,
            };
            let bin = OpaqueNoLightmap3dBinKey {
                asset_id: batch.mesh.into(),
            };
            let pair = (entity, main_entity);
            let index = InputUniformIndex(0);
            let kind = BinnedRenderPhaseType::NonMesh;
            if draw.masked {
                masked.add(batch_key, bin, pair, index, kind);
            } else {
                opaque.add(batch_key, bin, pair, index, kind);
            }
            queued.cameras.push((view, main_entity));
        }
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "shadow views and their light visibility are separate Bevy queries"
)]
fn queue_instance_shadows(
    mut pipelines: DepthPipelines,
    views: Query<(&LightEntity, &ExtractedView, &RenderLayers)>,
    lights: Query<&RenderShadowMapVisibleEntities>,
    instances: Query<(Entity, &MainEntity, &ExtractedInstances)>,
    draws: Res<DrawFunctions<Shadow>>,
    mut phases: ResMut<ViewBinnedRenderPhases<Shadow>>,
    mut queued: ResMut<QueuedDepth>,
    mut render_entities: Local<MainEntityHashMap<Entity>>,
) {
    if phases.is_empty() {
        return;
    }
    let draw_function = draws.read().id::<DrawInstanceDepth>();
    render_entities.clear();
    render_entities.extend(instances.iter().filter_map(|(entity, main, batch)| {
        (batch.casts_shadows && !batch.matrices.is_empty()).then_some((*main, entity))
    }));
    for (light, extracted, layers) in &views {
        let view = extracted.retained_view_entity;
        let (light, visibility_view, key) = match *light {
            LightEntity::Directional { light_entity, .. } => (
                light_entity,
                view,
                MeshPipelineKey::VIEW_PROJECTION_ORTHOGRAPHIC
                    | MeshPipelineKey::UNCLIPPED_DEPTH_ORTHO,
            ),
            LightEntity::Point {
                light_entity,
                face_index,
            } => (
                light_entity,
                RetainedViewEntity {
                    auxiliary_entity: None,
                    subview_index: face_index as u32,
                    ..view
                },
                MeshPipelineKey::VIEW_PROJECTION_PERSPECTIVE,
            ),
            LightEntity::Spot { light_entity } => (
                light_entity,
                RetainedViewEntity {
                    auxiliary_entity: None,
                    subview_index: 0,
                    ..view
                },
                MeshPipelineKey::VIEW_PROJECTION_PERSPECTIVE,
            ),
        };
        let (Some(phase), Some(visible)) = (
            phases.get_mut(&view),
            lights
                .get(light)
                .ok()
                .and_then(|light| light.subviews.get(&visibility_view))
                .and_then(|(_, visible)| visible.get::<Mesh3d>()),
        ) else {
            continue;
        };
        for (_, main) in visible.iter_visible() {
            let Some(&entity) = render_entities.get(main) else {
                continue;
            };
            let Ok((_, _, batch)) = instances.get(entity) else {
                continue;
            };
            if !batch.layers.intersects(layers) {
                continue;
            }
            let Some(draw) = pipelines.draw(batch, key) else {
                continue;
            };
            phase.add(
                ShadowBatchSetKey {
                    pipeline: draw.pipeline,
                    draw_function,
                    material_bind_group_index: draw.material_group,
                    slabs: draw.slabs,
                },
                ShadowBinKey {
                    asset_id: batch.mesh.into(),
                },
                (entity, *main),
                InputUniformIndex(0),
                BinnedRenderPhaseType::NonMesh,
            );
            queued.shadows.push((view, *main));
        }
    }
}
