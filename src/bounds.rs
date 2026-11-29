use bevy::{
    asset::AssetEventSystems,
    camera::{
        primitives::{Aabb, MeshAabb},
        visibility::{NoAutoAabb, NoFrustumCulling, VisibilitySystems},
    },
    ecs::entity::{EntityHashMap, EntityHashSet},
    platform::collections::HashMap,
    prelude::*,
};

use crate::{InstanceList, InstanceMaterial3d};

/// Selects how the batch's local-space culling bound is calculated.
///
/// Replace the component to change the policy or supply a new explicit bound.
#[derive(Clone, Copy, Debug, Default, PartialEq, Component)]
#[component(immutable)]
pub enum InstanceBounds {
    /// Computes a bound from the mesh and all instance transforms. This also
    /// applies when the component is omitted.
    #[default]
    Automatic,
    /// Uses the supplied bound for camera and shadow culling. Include the
    /// complete mesh extents across the batch's full range of motion.
    Explicit(Aabb),
}

pub(crate) fn install(app: &mut App) {
    app.init_resource::<BoundsUpdates>()
        .add_observer(on_insert)
        .add_observer(on_remove)
        .add_systems(
            PostUpdate,
            (collect_changes, update_bounds)
                .chain()
                .after(AssetEventSystems)
                .after(VisibilitySystems::CalculateBounds)
                .before(VisibilitySystems::CheckVisibility),
        );
}

#[derive(Default, Resource)]
struct BoundsUpdates {
    dirty: EntityHashSet,
    entity_meshes: EntityHashMap<AssetId<Mesh>>,
    mesh_entities: HashMap<AssetId<Mesh>, EntityHashSet>,
}

impl BoundsUpdates {
    fn track(&mut self, entity: Entity, mesh: Option<AssetId<Mesh>>) {
        if self.entity_meshes.get(&entity).copied() == mesh {
            return;
        }
        if let Some(previous) = self.entity_meshes.remove(&entity) {
            let entities = self.mesh_entities.get_mut(&previous).unwrap();
            entities.remove(&entity);
            if entities.is_empty() {
                self.mesh_entities.remove(&previous);
            }
        }
        if let Some(mesh) = mesh {
            self.entity_meshes.insert(entity, mesh);
            self.mesh_entities.entry(mesh).or_default().insert(entity);
        }
    }

    fn invalidate(&mut self, entity: Entity, is_batch: bool) {
        if is_batch || self.entity_meshes.contains_key(&entity) {
            self.dirty.insert(entity);
        }
    }
}

type BatchComponents = (
    Mesh3d,
    InstanceList,
    InstanceMaterial3d,
    InstanceBounds,
    NoAutoAabb,
    NoFrustumCulling,
);
type HasBatch = (With<InstanceList>, With<InstanceMaterial3d>);

fn on_insert(
    event: On<Insert<BatchComponents>>,
    batches: Query<(), HasBatch>,
    mut updates: ResMut<BoundsUpdates>,
) {
    updates.invalidate(event.entity, batches.contains(event.entity));
}

fn on_remove(
    event: On<Remove<(BatchComponents, Aabb)>>,
    batches: Query<(), HasBatch>,
    mut updates: ResMut<BoundsUpdates>,
) {
    updates.invalidate(event.entity, batches.contains(event.entity));
}

type ChangedBoundsInputs = (
    HasBatch,
    Without<NoAutoAabb>,
    Without<NoFrustumCulling>,
    Or<(Changed<InstanceList>, Changed<Mesh3d>)>,
);

fn collect_changes(
    changed: Query<Entity, ChangedBoundsInputs>,
    mut mesh_events: MessageReader<AssetEvent<Mesh>>,
    mut updates: ResMut<BoundsUpdates>,
) {
    // Mutable component access does not produce lifecycle events.
    let BoundsUpdates {
        dirty,
        mesh_entities,
        ..
    } = updates.as_mut();
    dirty.extend(changed.iter());
    for event in mesh_events.read() {
        let id = match *event {
            AssetEvent::Added { id } | AssetEvent::Modified { id } | AssetEvent::Removed { id } => {
                id
            }
            _ => continue,
        };
        if let Some(entities) = mesh_entities.get(&id) {
            dirty.extend(entities.iter().copied());
        }
    }
}

/// Records which stock bounds marker belongs to the plugin.
#[derive(Component)]
struct AppliedExplicitBounds {
    owns_no_auto_aabb: bool,
}

#[expect(
    clippy::type_complexity,
    reason = "the query covers both explicit and ordinary mesh bounds"
)]
fn update_bounds(
    mut commands: Commands,
    meshes: Res<Assets<Mesh>>,
    mut updates: ResMut<BoundsUpdates>,
    mut pending: Local<EntityHashSet>,
    mut entities: Query<(
        Option<&Mesh3d>,
        Option<&InstanceList>,
        Has<InstanceMaterial3d>,
        Has<NoAutoAabb>,
        Has<NoFrustumCulling>,
        Option<&InstanceBounds>,
        Option<&AppliedExplicitBounds>,
        Option<&mut Aabb>,
    )>,
) {
    std::mem::swap(&mut updates.dirty, &mut pending);
    for entity in pending.drain() {
        let Ok((mesh, instances, has_material, manual, uncullable, policy, applied, existing)) =
            entities.get_mut(entity)
        else {
            updates.track(entity, None);
            continue;
        };
        let batch = instances.filter(|_| has_material);
        let previous = updates.entity_meshes.get(&entity).copied();
        let mesh_id = mesh.map(|mesh| mesh.id());
        let owns_marker = applied.is_some_and(|state| state.owns_no_auto_aabb);

        let next = if let Some(InstanceBounds::Explicit(bounds)) =
            policy.filter(|_| batch.is_some() && mesh_id.is_some())
        {
            updates.track(entity, None);
            if !manual {
                commands.entity(entity).insert(NoAutoAabb);
            }
            if applied.is_none() || (!manual && !owns_marker) {
                commands.entity(entity).insert(AppliedExplicitBounds {
                    owns_no_auto_aabb: owns_marker || !manual,
                });
            }
            Some(*bounds)
        } else {
            if applied.is_some() {
                let mut entity = commands.entity(entity);
                entity.remove::<AppliedExplicitBounds>();
                if owns_marker {
                    entity.remove::<NoAutoAabb>();
                }
            }
            let automatic = (!manual || owns_marker) && !uncullable;
            updates.track(entity, mesh_id.filter(|_| automatic && batch.is_some()));
            if !automatic || (batch.is_none() && previous.is_none() && applied.is_none()) {
                continue;
            }
            mesh_id
                .and_then(|id| meshes.get(id))
                .and_then(MeshAabb::get_aabb)
                .map(|base| match batch {
                    Some(instances) if !instances.is_empty() => instance_bounds(base, instances),
                    _ => base,
                })
        };
        match (next, existing) {
            (Some(next), Some(mut existing)) => {
                existing.set_if_neq(next);
            }
            (Some(next), None) => {
                commands.entity(entity).insert(next);
            }
            (None, Some(_)) => {
                commands.entity(entity).remove::<Aabb>();
            }
            (None, None) => {}
        }
    }
}

fn instance_bounds(mesh: Aabb, instances: &[Mat4]) -> Aabb {
    let mut min = Vec3::splat(f32::INFINITY);
    let mut max = Vec3::splat(f32::NEG_INFINITY);
    let center = Vec3::from(mesh.center);
    let half = Vec3::from(mesh.half_extents);
    for instance in instances {
        let rotation = Mat3::from_quat(Quat::from_array(instance.y_axis.to_array()));
        let scale = instance.z_axis.truncate();
        let axes = Mat3::from_cols(
            rotation.x_axis * scale.x,
            rotation.y_axis * scale.y,
            rotation.z_axis * scale.z,
        );
        let center = axes * center + instance.x_axis.truncate();
        let extent =
            axes.x_axis.abs() * half.x + axes.y_axis.abs() * half.y + axes.z_axis.abs() * half.z;
        min = min.min(center - extent);
        max = max.max(center + extent);
    }
    Aabb::from_min_max(min, max)
}

#[cfg(test)]
mod tests {
    use super::*;
    use bevy::asset::AssetPlugin;

    #[test]
    fn explicit_policy_survives_mesh_changes_and_restores_automatic_bounds() {
        let mut app = App::new();
        app.add_plugins((MinimalPlugins, AssetPlugin::default()))
            .init_asset::<Mesh>()
            .add_systems(
                PostUpdate,
                bevy::camera::visibility::calculate_bounds
                    .in_set(VisibilitySystems::CalculateBounds)
                    .after(AssetEventSystems),
            );
        install(&mut app);

        let world = app.world_mut();
        let mut meshes = world.resource_mut::<Assets<Mesh>>();
        let mesh = meshes.add(Cuboid::from_length(2.0));
        let other = meshes.add(Cuboid::from_length(6.0));
        let mut list = InstanceList::new_empty(1);
        crate::set_position(&mut list[0], Vec3::X * 10.0);
        let fixed = Aabb::from_min_max(Vec3::splat(-20.0), Vec3::splat(20.0));
        let entity = world
            .spawn((
                Mesh3d(mesh),
                InstanceMaterial3d(Handle::default()),
                list,
                InstanceBounds::Explicit(fixed),
            ))
            .id();
        let bounds = |app: &App| *app.world().get::<Aabb>(entity).unwrap();
        app.update();
        assert_eq!(bounds(&app), fixed);
        assert!(app.world().get::<NoAutoAabb>(entity).is_some());

        app.world_mut().get_mut::<Mesh3d>(entity).unwrap().0 = other;
        crate::set_position(
            &mut app.world_mut().get_mut::<InstanceList>(entity).unwrap()[0],
            Vec3::X * 15.0,
        );
        app.update();
        assert_eq!(bounds(&app), fixed);
        assert!(
            !app.world()
                .resource::<BoundsUpdates>()
                .entity_meshes
                .contains_key(&entity)
        );

        let replacement = Aabb::from_min_max(Vec3::splat(-30.0), Vec3::splat(30.0));
        app.world_mut()
            .entity_mut(entity)
            .insert(InstanceBounds::Explicit(replacement));
        app.update();
        assert_eq!(bounds(&app), replacement);

        app.world_mut()
            .entity_mut(entity)
            .remove::<InstanceBounds>();
        app.update();
        assert!(app.world().get::<NoAutoAabb>(entity).is_none());
        assert_eq!(bounds(&app).center.x, 15.0);
        assert_eq!(bounds(&app).half_extents.x, 3.0);

        app.world_mut()
            .entity_mut(entity)
            .insert((NoAutoAabb, InstanceBounds::Explicit(fixed)));
        app.update();
        assert_eq!(bounds(&app), fixed);
        app.world_mut()
            .entity_mut(entity)
            .insert(InstanceBounds::Automatic);
        app.update();
        assert!(app.world().get::<NoAutoAabb>(entity).is_some());
    }

    #[test]
    fn bounds_follow_mesh_assets_mutations_and_component_removal() {
        let mut app = App::new();
        app.add_plugins((MinimalPlugins, AssetPlugin::default()))
            .init_asset::<Mesh>();
        install(&mut app);

        let world = app.world_mut();
        let mut meshes = world.resource_mut::<Assets<Mesh>>();
        let first = meshes.reserve_handle();
        let second = meshes.add(Cuboid::from_length(4.0));
        let mut list = InstanceList::new_empty(1);
        crate::set_position(&mut list[0], Vec3::X * 10.0);
        let entity = world
            .spawn((
                Mesh3d(first.clone()),
                InstanceMaterial3d(Handle::default()),
                list,
            ))
            .id();
        app.update();
        assert!(app.world().get::<Aabb>(entity).is_none());

        app.world_mut()
            .resource_mut::<Assets<Mesh>>()
            .insert(first.id(), Mesh::from(Cuboid::from_length(2.0)))
            .unwrap();
        app.update();
        let bounds = |app: &App| *app.world().get::<Aabb>(entity).unwrap();
        assert_eq!(bounds(&app).half_extents.x, 1.0);
        assert_eq!(bounds(&app).center.x, 10.0);

        app.world_mut().get_mut::<Mesh3d>(entity).unwrap().0 = second.clone();
        crate::set_position(
            &mut app.world_mut().get_mut::<InstanceList>(entity).unwrap()[0],
            Vec3::X * 20.0,
        );
        app.update();
        assert_eq!(bounds(&app).half_extents.x, 2.0);
        assert_eq!(bounds(&app).center.x, 20.0);

        let manual = Aabb::from_min_max(Vec3::splat(-30.0), Vec3::splat(30.0));
        app.world_mut()
            .entity_mut(entity)
            .insert((manual, NoAutoAabb));
        app.update();
        assert_eq!(bounds(&app), manual);
        app.world_mut().entity_mut(entity).remove::<NoAutoAabb>();
        app.update();
        assert_eq!(bounds(&app).center.x, 20.0);

        app.world_mut().entity_mut(entity).remove::<InstanceList>();
        app.update();
        assert_eq!(bounds(&app).center.x, 0.0);
        assert!(
            !app.world()
                .resource::<BoundsUpdates>()
                .entity_meshes
                .contains_key(&entity)
        );
    }
}
