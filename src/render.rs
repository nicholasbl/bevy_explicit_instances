use std::{any::TypeId, sync::Arc};

use bevy::{
    asset::{embedded_asset, load_embedded_asset},
    camera::visibility::RenderLayers,
    core_pipeline::{
        core_3d::{AlphaMask3d, Opaque3d, Opaque3dBatchSetKey, Opaque3dBinKey},
        prepass::{OpaqueNoLightmap3dBatchSetKey, OpaqueNoLightmap3dBinKey},
    },
    ecs::{query::QueryItem, system::lifetimeless::*},
    light::{NotShadowCaster, NotShadowReceiver, TransmittedShadowReceiver},
    mesh::{MeshVertexBufferLayoutRef, VertexBufferLayout},
    pbr::{
        MATERIAL_BIND_GROUP_INDEX, Material, MaterialPipeline, MaterialPipelineKey, MeshFlags,
        MeshPipeline, MeshPipelineKey, MeshPipelineSystems, MeshTransforms, MeshUniform,
        PreparedMaterial, SetMeshViewBindGroup, SetMeshViewBindingArrayBindGroup,
        StandardMaterialKey, ViewKeyCache, alpha_mode_pipeline_key, queue_material_meshes,
    },
    prelude::*,
    render::{
        Render, RenderApp, RenderStartup, RenderSystems,
        erased_render_asset::ErasedRenderAssets,
        extract_component::{ExtractComponent, ExtractComponentPlugin},
        material_bind_groups::{MaterialBindGroupAllocators, MaterialBindGroupSlot},
        mesh::{
            MeshMetadataFallbackBuffer, RenderMesh, RenderMeshBufferInfo, allocator::MeshAllocator,
        },
        render_asset::RenderAssets,
        render_phase::{
            AddRenderCommand, BinnedRenderPhaseType, DrawFunctions, InputUniformIndex, PhaseItem,
            RenderCommand, RenderCommandResult, SetItemPipeline, TrackedRenderPass,
            ViewBinnedRenderPhases,
        },
        render_resource::*,
        renderer::{RenderDevice, RenderQueue},
        sync_component::SyncComponent,
        sync_world::MainEntity,
        view::{ExtractedView, RetainedViewEntity, visibility::RenderExtractedVisibleEntities},
    },
    shader::{ShaderDefVal, ShaderRef},
};

use crate::{InstanceList, InstanceMaterial3d};

mod depth;

pub(crate) fn install(app: &mut App) {
    if app.get_sub_app(RenderApp).is_none() {
        return;
    }
    embedded_asset!(app, "instance.wesl");
    app.add_plugins(ExtractComponentPlugin::<InstanceMaterial3d>::default());
    let render_app = app.sub_app_mut(RenderApp);
    depth::install(render_app);
    render_app
        .init_resource::<SpecializedMeshPipelines<InstancePipeline>>()
        .init_resource::<QueuedInstances>()
        .add_render_command::<Opaque3d, DrawInstances>()
        .add_render_command::<AlphaMask3d, DrawInstances>()
        .add_systems(RenderStartup, init_pipeline.after(MeshPipelineSystems))
        .add_systems(
            Render,
            (
                clear_queue.before(queue_material_meshes),
                queue_instances.after(queue_material_meshes),
            )
                .in_set(RenderSystems::QueueMeshes),
        )
        .add_systems(
            Render,
            prepare_instances.in_set(RenderSystems::PrepareResources),
        );
}

impl SyncComponent<RenderApp> for InstanceMaterial3d {
    type Target = (ExtractedInstances, PreparedInstances);
}

impl ExtractComponent<RenderApp> for InstanceMaterial3d {
    type QueryData = (
        &'static Self,
        Option<&'static Mesh3d>,
        Option<&'static InstanceList>,
        &'static GlobalTransform,
        &'static ViewVisibility,
        Has<NotShadowReceiver>,
        Has<TransmittedShadowReceiver>,
        Has<NotShadowCaster>,
        Option<&'static RenderLayers>,
    );
    type QueryFilter = ();
    type Out = ExtractedInstances;

    fn extract_component(
        (
            material,
            mesh,
            instances,
            transform,
            visibility,
            no_shadows,
            transmitted_shadows,
            no_cast,
            layers,
        ): QueryItem<'_, '_, Self::QueryData>,
    ) -> Option<Self::Out> {
        let mut flags = MeshFlags::LOD_INDEX_MASK;
        flags.set(MeshFlags::SHADOW_RECEIVER, !no_shadows);
        flags.set(
            MeshFlags::TRANSMITTED_SHADOW_RECEIVER,
            transmitted_shadows && !no_shadows,
        );
        flags.set(
            MeshFlags::SIGN_DETERMINANT_MODEL_3X3,
            transform.affine().matrix3.determinant().is_sign_positive(),
        );
        Some(ExtractedInstances {
            mesh: mesh?.id(),
            material: material.0.id(),
            matrices: instances?.instances.clone(),
            transform: *transform,
            visible: visibility.get(),
            flags: flags.bits(),
            casts_shadows: !no_cast,
            layers: layers.cloned().unwrap_or_default(),
        })
    }
}

#[derive(Component)]
pub struct ExtractedInstances {
    mesh: AssetId<Mesh>,
    material: AssetId<StandardMaterial>,
    matrices: Arc<[Mat4]>,
    transform: GlobalTransform,
    visible: bool,
    flags: u32,
    casts_shadows: bool,
    layers: RenderLayers,
}

#[derive(Resource)]
struct InstancePipeline {
    material_pipeline: MaterialPipeline,
    vertex_shader: Handle<Shader>,
    fragment_shader: Handle<Shader>,
    material_layout: BindGroupLayoutDescriptor,
}

fn init_pipeline(
    mut commands: Commands,
    assets: Res<AssetServer>,
    device: Res<RenderDevice>,
    mesh_pipeline: Res<MeshPipeline>,
) {
    let fragment_shader = match StandardMaterial::fragment_shader() {
        ShaderRef::Handle(handle) => handle,
        ShaderRef::Path(path) => assets.load(path),
        ShaderRef::Default => mesh_pipeline.shader.clone(),
    };
    commands.insert_resource(InstancePipeline {
        material_pipeline: MaterialPipeline {
            mesh_pipeline: mesh_pipeline.clone(),
        },
        vertex_shader: load_embedded_asset!(assets.as_ref(), "instance.wesl"),
        fragment_shader,
        material_layout: StandardMaterial::bind_group_layout_descriptor(&device),
    });
}

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
struct PipelineKey {
    mesh: MeshPipelineKey,
    material: StandardMaterialKey,
    bindless: bool,
}

impl SpecializedMeshPipeline for InstancePipeline {
    type Key = PipelineKey;

    fn specialize(
        &self,
        key: PipelineKey,
        layout: &MeshVertexBufferLayoutRef,
    ) -> Result<RenderPipelineDescriptor, SpecializedMeshPipelineError> {
        let mut descriptor = self
            .material_pipeline
            .mesh_pipeline
            .specialize(key.mesh, layout)?;
        descriptor.label = Some("explicit instances".into());
        descriptor.vertex.shader = self.vertex_shader.clone();
        descriptor.vertex.buffers.push(instance_vertex_layout());
        descriptor
            .layout
            .insert(MATERIAL_BIND_GROUP_INDEX, self.material_layout.clone());
        let fragment = descriptor.fragment.as_mut().expect("forward mesh fragment");
        fragment.shader = self.fragment_shader.clone();
        for defs in [
            &mut descriptor.vertex.shader_defs,
            &mut fragment.shader_defs,
        ] {
            defs.push(ShaderDefVal::UInt(
                "MATERIAL_BIND_GROUP".into(),
                MATERIAL_BIND_GROUP_INDEX as u32,
            ));
            if key.bindless {
                defs.push("BINDLESS".into());
            }
        }
        StandardMaterial::specialize(
            &self.material_pipeline,
            &mut descriptor,
            layout,
            MaterialPipelineKey {
                mesh_key: key.mesh,
                bind_group_data: key.material,
            },
        )?;
        Ok(descriptor)
    }
}

fn instance_vertex_layout() -> VertexBufferLayout {
    VertexBufferLayout {
        array_stride: size_of::<Mat4>() as u64,
        step_mode: VertexStepMode::Instance,
        attributes: (0..4)
            .map(|column| VertexAttribute {
                format: VertexFormat::Float32x4,
                offset: u64::from(column) * 16,
                shader_location: 8 + column,
            })
            .collect(),
    }
}

fn supports_batch(mesh: &RenderMesh, material: &PreparedMaterial) -> bool {
    !material.properties.reads_view_transmission_texture
        && matches!(
            material.properties.alpha_mode,
            AlphaMode::Opaque | AlphaMode::AlphaToCoverage | AlphaMode::Mask(_)
        )
        && !mesh.has_morph_targets()
        && !mesh.layout.0.contains(Mesh::ATTRIBUTE_JOINT_INDEX)
        && mesh.layout.0.contains(Mesh::ATTRIBUTE_POSITION)
}

// Core 3D phases retain their bins. Clear our entries before Bevy queues its
// ordinary materials so an entity can switch rendering paths in either direction.
#[derive(Resource, Default)]
struct QueuedInstances(Vec<(RetainedViewEntity, MainEntity)>);

fn clear_queue(
    mut previous: ResMut<QueuedInstances>,
    mut opaque: ResMut<ViewBinnedRenderPhases<Opaque3d>>,
    mut masked: ResMut<ViewBinnedRenderPhases<AlphaMask3d>>,
) {
    for (view, entity) in previous.0.drain(..) {
        if let Some(phase) = opaque.get_mut(&view) {
            phase.remove(entity);
        }
        if let Some(phase) = masked.get_mut(&view) {
            phase.remove(entity);
        }
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "both Bevy render phases share the same view and asset traversal"
)]
fn queue_instances(
    pipeline: Res<InstancePipeline>,
    cache: Res<PipelineCache>,
    mut pipelines: ResMut<SpecializedMeshPipelines<InstancePipeline>>,
    meshes: Res<RenderAssets<RenderMesh>>,
    materials: Res<ErasedRenderAssets<PreparedMaterial>>,
    allocator: Res<MeshAllocator>,
    view_keys: Res<ViewKeyCache>,
    views: Query<(&ExtractedView, &RenderExtractedVisibleEntities)>,
    instances: Query<&ExtractedInstances>,
    opaque_draws: Res<DrawFunctions<Opaque3d>>,
    masked_draws: Res<DrawFunctions<AlphaMask3d>>,
    mut opaque_phases: ResMut<ViewBinnedRenderPhases<Opaque3d>>,
    mut masked_phases: ResMut<ViewBinnedRenderPhases<AlphaMask3d>>,
    mut queued: ResMut<QueuedInstances>,
) {
    let opaque_draw = opaque_draws.read().id::<DrawInstances>();
    let masked_draw = masked_draws.read().id::<DrawInstances>();
    for (view, visible) in &views {
        let view = view.retained_view_entity;
        let (Some(opaque), Some(masked), Some(&view_key), Some(visible)) = (
            opaque_phases.get_mut(&view),
            masked_phases.get_mut(&view),
            view_keys.get(&view),
            visible.classes.get(&TypeId::of::<InstanceMaterial3d>()),
        ) else {
            continue;
        };
        for &(entity, main_entity) in &visible.entities {
            let Ok(batch) = instances.get(entity) else {
                continue;
            };
            if batch.matrices.is_empty() {
                continue;
            }
            let (Some(mesh), Some(material), Some(slabs)) = (
                meshes.get(batch.mesh),
                materials.get(batch.material.untyped()),
                allocator.mesh_slabs(&batch.mesh),
            ) else {
                continue;
            };
            if !supports_batch(mesh, material) {
                continue;
            }
            let properties = &material.properties;
            let alpha = properties.alpha_mode;
            let mesh_key = view_key
                | MeshPipelineKey::from_bits_retain(mesh.key_bits.bits())
                | properties
                    .mesh_pipeline_key_bits
                    .downcast::<MeshPipelineKey>()
                | alpha_mode_pipeline_key(alpha, &Msaa::from_samples(view_key.msaa_samples()));
            let key = PipelineKey {
                mesh: mesh_key,
                material: properties.material_key.to_key(),
                bindless: properties.bindless,
            };
            let pipeline = match pipelines.specialize(&cache, &pipeline, key, &mesh.layout) {
                Ok(pipeline) => pipeline,
                Err(error) => {
                    error!("Failed to specialize the explicit instance pipeline: {error}");
                    continue;
                }
            };
            let asset_id = batch.mesh.into();
            let material_bind_group_index = Some(material.binding.group.0);
            let pair = (entity, main_entity);
            // NonMesh phase items use the plugin's direct draw and local mesh
            // record, so Bevy doesn't allocate a batch uniform index for them.
            let unused_index = InputUniformIndex(0);
            if matches!(alpha, AlphaMode::Mask(_)) {
                masked.add(
                    OpaqueNoLightmap3dBatchSetKey {
                        pipeline,
                        draw_function: masked_draw,
                        material_bind_group_index,
                        slabs,
                    },
                    OpaqueNoLightmap3dBinKey { asset_id },
                    pair,
                    unused_index,
                    BinnedRenderPhaseType::NonMesh,
                );
            } else {
                opaque.add(
                    Opaque3dBatchSetKey {
                        pipeline,
                        draw_function: opaque_draw,
                        material_bind_group_index,
                        slabs,
                        lightmap_slab: None,
                    },
                    Opaque3dBinKey { asset_id },
                    pair,
                    unused_index,
                    BinnedRenderPhaseType::NonMesh,
                );
            }
            queued.0.push((view, main_entity));
        }
    }
}

#[derive(PartialEq)]
struct ModelData {
    transform: GlobalTransform,
    flags: u32,
    first_vertex: u32,
    material_slot: MaterialBindGroupSlot,
    metadata_index: u32,
}

#[derive(Component)]
pub struct PreparedInstances {
    matrices: Arc<[Mat4]>,
    vertex_buffer: Buffer,
    model: GpuArrayBuffer<MeshUniform>,
    model_data: ModelData,
    mesh_bind_group: BindGroup,
    metadata_buffer: BufferId,
}

#[expect(
    clippy::too_many_arguments,
    reason = "Bevy provides the mesh, material, and GPU resources independently"
)]
fn prepare_instances(
    mut commands: Commands,
    mut instances: Query<(Entity, &ExtractedInstances, Option<&mut PreparedInstances>)>,
    pipeline: Res<MeshPipeline>,
    cache: Res<PipelineCache>,
    device: Res<RenderDevice>,
    queue: Res<RenderQueue>,
    allocator: Res<MeshAllocator>,
    fallback: Option<Res<MeshMetadataFallbackBuffer>>,
    materials: Res<ErasedRenderAssets<PreparedMaterial>>,
) {
    for (entity, batch, prepared) in &mut instances {
        if !batch.visible || batch.matrices.is_empty() {
            continue;
        }
        let (Some(vertices), Some(material), Some(fallback)) = (
            allocator.mesh_vertex_slice(&batch.mesh),
            materials.get(batch.material.untyped()),
            fallback.as_deref(),
        ) else {
            continue;
        };
        let metadata = allocator.mesh_metadata_slice(&batch.mesh);
        let (metadata_buffer, metadata_index) = metadata
            .map(|slice| (slice.buffer, slice.range.start))
            .unwrap_or((&fallback.buffer, 0));
        let data = ModelData {
            transform: batch.transform,
            flags: batch.flags,
            first_vertex: vertices.range.start,
            material_slot: material.binding.slot,
            metadata_index,
        };
        let bytes = bytemuck::cast_slice(batch.matrices.as_ref());
        if bytes.len() as u64 > device.limits().max_buffer_size
            || batch.matrices.len() > u32::MAX as usize
        {
            bevy::log::warn_once!("Explicit instance list exceeds the GPU draw limits");
            continue;
        }
        if let Some(mut prepared) = prepared {
            if !Arc::ptr_eq(&prepared.matrices, &batch.matrices) {
                if bytes.len() as u64 > prepared.vertex_buffer.size() {
                    prepared.vertex_buffer = create_vertex_buffer(&device, &queue, bytes);
                } else {
                    queue.write_buffer(&prepared.vertex_buffer, 0, bytes);
                }
                prepared.matrices = batch.matrices.clone();
            }
            if prepared.model_data != data {
                write_model(&mut prepared.model, &data, &device, &queue);
                prepared.model_data = data;
            }
            if prepared.metadata_buffer != metadata_buffer.id() {
                prepared.mesh_bind_group = pipeline.mesh_layouts.model_only(
                    &device,
                    &cache,
                    &prepared.model.binding().unwrap(),
                    metadata_buffer,
                );
                prepared.metadata_buffer = metadata_buffer.id();
            }
        } else {
            let mut model = GpuArrayBuffer::new(&device.limits());
            write_model(&mut model, &data, &device, &queue);
            let mesh_bind_group = pipeline.mesh_layouts.model_only(
                &device,
                &cache,
                &model.binding().unwrap(),
                metadata_buffer,
            );
            commands.entity(entity).insert(PreparedInstances {
                matrices: batch.matrices.clone(),
                vertex_buffer: create_vertex_buffer(&device, &queue, bytes),
                model,
                model_data: data,
                mesh_bind_group,
                metadata_buffer: metadata_buffer.id(),
            });
        }
    }
}

fn create_vertex_buffer(device: &RenderDevice, queue: &RenderQueue, bytes: &[u8]) -> Buffer {
    let len = bytes.len() as u64;
    let capacity = len.next_power_of_two().min(device.limits().max_buffer_size);
    let buffer = device.create_buffer(&BufferDescriptor {
        label: Some("explicit instance matrices"),
        size: capacity,
        usage: BufferUsages::VERTEX | BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    queue.write_buffer(&buffer, 0, bytes);
    buffer
}

fn write_model(
    buffer: &mut GpuArrayBuffer<MeshUniform>,
    data: &ModelData,
    device: &RenderDevice,
    queue: &RenderQueue,
) {
    let transform = data.transform.affine().into();
    buffer.clear();
    buffer.push(MeshUniform::new(
        &MeshTransforms {
            world_from_local: transform,
            previous_world_from_local: transform,
            flags: data.flags,
        },
        data.first_vertex,
        data.material_slot,
        None,
        None,
        None,
        None,
        Some(data.metadata_index),
    ));
    buffer.write_buffer(device, queue);
}

type DrawInstances = (
    SetItemPipeline,
    SetMeshViewBindGroup<0>,
    SetMeshViewBindingArrayBindGroup<1>,
    DrawInstanceMesh,
);

struct DrawInstanceMesh;

impl<P: PhaseItem> RenderCommand<P> for DrawInstanceMesh {
    type Param = (
        SRes<RenderAssets<RenderMesh>>,
        SRes<MeshAllocator>,
        SRes<ErasedRenderAssets<PreparedMaterial>>,
        SRes<MaterialBindGroupAllocators>,
    );
    type ViewQuery = ();
    type ItemQuery = (Read<ExtractedInstances>, Read<PreparedInstances>);

    fn render<'w>(
        _item: &P,
        _view: (),
        batch: Option<(&'w ExtractedInstances, &'w PreparedInstances)>,
        (meshes, allocator, materials, material_bind_groups): bevy::ecs::system::SystemParamItem<
            'w,
            '_,
            Self::Param,
        >,
        pass: &mut TrackedRenderPass<'w>,
    ) -> RenderCommandResult {
        let Some((batch, prepared)) = batch else {
            return RenderCommandResult::Skip;
        };
        if !Arc::ptr_eq(&batch.matrices, &prepared.matrices) {
            return RenderCommandResult::Skip;
        }
        let allocator = allocator.into_inner();
        let (Some(mesh), Some(vertices), Some(material)) = (
            meshes.into_inner().get(batch.mesh),
            allocator.mesh_vertex_slice(&batch.mesh),
            materials.into_inner().get(batch.material.untyped()),
        ) else {
            return RenderCommandResult::Skip;
        };
        let Some(material_group) = material_bind_groups
            .into_inner()
            .get(&TypeId::of::<StandardMaterial>())
            .and_then(|allocator| allocator.get(material.binding.group))
            .and_then(|slab| slab.bind_group())
        else {
            return RenderCommandResult::Skip;
        };

        let offsets: &[_] = match prepared.model {
            GpuArrayBuffer::Uniform(_) => &[0],
            GpuArrayBuffer::Storage(_) => &[],
        };
        pass.set_bind_group(2, &prepared.mesh_bind_group, offsets);
        pass.set_bind_group(MATERIAL_BIND_GROUP_INDEX, material_group, &[]);
        pass.set_vertex_buffer(0, vertices.buffer.slice(..));
        pass.set_vertex_buffer(1, prepared.vertex_buffer.slice(..));
        let instance_range = 0..batch.matrices.len() as u32;
        match mesh.buffer_info {
            RenderMeshBufferInfo::Indexed {
                index_format,
                count,
            } => {
                let Some(indices) = allocator.mesh_index_slice(&batch.mesh) else {
                    return RenderCommandResult::Skip;
                };
                pass.set_index_buffer(indices.buffer.slice(..), index_format);
                pass.draw_indexed(
                    indices.range.start..indices.range.start + count,
                    vertices.range.start as i32,
                    instance_range,
                );
            }
            RenderMeshBufferInfo::NonIndexed => {
                pass.draw(
                    vertices.range.start..vertices.range.start + mesh.vertex_count,
                    instance_range,
                );
            }
        }
        RenderCommandResult::Success
    }
}
