//! Explicit 3D instancing with Bevy's forward `StandardMaterial` shader.
//!
//! Add [`ExplicitInstancesPlugin`] after Bevy's default plugins and spawn a
//! `Mesh3d`, [`InstanceMaterial3d`], and [`InstanceList`] on the same entity.
//! The entity's transform places the entire list in the world.
//!
//! Supports static meshes and opaque, alpha-masked, and alpha-to-coverage
//! materials. Instances cast and receive shadows with Bevy's lights and
//! participate in a camera's depth-only prepass. Normal, motion-vector, and
//! deferred prepasses, lightmaps, and screen-space transmission are outside
//! the forward instance path. Mirroring reverses face winding. Use a material
//! without face culling for lists that mix winding orientations.
//!
//! ```no_run
//! use bevy::prelude::*;
//! use bevy_explicit_instances::{ExplicitInstancesPlugin, InstanceList, InstanceMaterial3d, pack_instance};
//!
//! App::new()
//!     .add_plugins((DefaultPlugins, ExplicitInstancesPlugin))
//!     .add_systems(Startup, spawn_instances)
//!     .run();
//!
//! fn spawn_instances(
//!     mut commands: Commands,
//!     mut meshes: ResMut<Assets<Mesh>>,
//!     mut materials: ResMut<Assets<StandardMaterial>>,
//! ) {
//!     let matrices = [-1.0, 1.0].map(|x| {
//!         pack_instance(Vec3::X * x, Quat::IDENTITY, Vec3::ONE, Vec2::ZERO, Vec2::ONE)
//!     });
//!     commands.spawn((
//!         Mesh3d(meshes.add(Cuboid::default())),
//!         InstanceMaterial3d(materials.add(StandardMaterial::default())),
//!         InstanceList::new(matrices.to_vec()),
//!     ));
//!     commands.spawn(DirectionalLight::default());
//!     commands.spawn((
//!         Camera3d::default(),
//!         Transform::from_xyz(3.0, 2.0, 5.0).looking_at(Vec3::ZERO, Vec3::Y),
//!     ));
//! }
//! ```

use std::{
    ops::{Deref, DerefMut},
    sync::Arc,
};

use bevy::{
    camera::visibility::{self, VisibilityClass},
    prelude::*,
};

mod bounds;
mod render;

pub use bounds::InstanceBounds;

/// Installs the renderer for explicit instance lists.
#[derive(Default)]
pub struct ExplicitInstancesPlugin;

impl Plugin for ExplicitInstancesPlugin {
    fn build(&self, app: &mut App) {
        render::install(app);
        bounds::install(app);
    }
}

/// The shared standard material of an explicit instance list.
///
/// Use this component in place of `MeshMaterial3d<StandardMaterial>` on a
/// list entity. An ordinary mesh can use the same material handle.
#[derive(Clone, Component)]
#[require(VisibilityClass)]
#[component(on_add = visibility::add_visibility_class::<Self>)]
pub struct InstanceMaterial3d(pub Handle<StandardMaterial>);

/// Packed instance matrices, relative to the list entity's transform.
///
/// Each matrix stores position in the first column, a unit quaternion in the
/// second, scale in the third, and UV offset and scale in the fourth. Use
/// [`pack_instance`] to construct matrices in this layout.
#[derive(Debug, Default, Clone, Component)]
pub struct InstanceList {
    instances: Arc<[Mat4]>,
}

impl InstanceList {
    pub fn new(instances: Vec<Mat4>) -> Self {
        Self {
            instances: instances.into(),
        }
    }

    /// Creates a list of `length` instances with default transforms and UVs.
    pub fn new_empty(length: usize) -> Self {
        Self::new(vec![
            pack_instance(
                Vec3::ZERO,
                Quat::IDENTITY,
                Vec3::ONE,
                Vec2::ZERO,
                Vec2::ONE
            );
            length
        ])
    }

    pub fn set(&mut self, at: usize, matrix: Mat4) -> Option<()> {
        if at >= self.len() {
            return None;
        }
        self[at] = matrix;
        Some(())
    }
}

impl Deref for InstanceList {
    type Target = [Mat4];

    fn deref(&self) -> &Self::Target {
        &self.instances
    }
}

impl DerefMut for InstanceList {
    fn deref_mut(&mut self) -> &mut Self::Target {
        Arc::make_mut(&mut self.instances)
    }
}

/// Packs an instance transform and atlas region into four matrix columns.
///
/// The shader applies `uv * uv_scale + uv_offset` to the mesh UVs.
pub fn pack_instance(
    position: Vec3,
    rotation: Quat,
    scale: Vec3,
    uv_offset: Vec2,
    uv_scale: Vec2,
) -> Mat4 {
    Mat4::from_cols(
        position.extend(0.0),
        Vec4::from_array(rotation.to_array()),
        scale.extend(0.0),
        Vec4::new(uv_offset.x, uv_offset.y, uv_scale.x, uv_scale.y),
    )
}

/// Set the position of a packed instance
#[inline]
pub fn set_position(instance: &mut Mat4, position: Vec3) {
    instance.x_axis = position.extend(0.0);
}

/// Set the rotation of a packed instance
#[inline]
pub fn set_rotation(instance: &mut Mat4, rotation: Quat) {
    instance.y_axis = rotation.to_array().into();
}

/// Set the scale of a packed instance
#[inline]
pub fn set_scale(instance: &mut Mat4, scale: Vec3) {
    instance.z_axis = scale.extend(0.0);
}

/// Set the texture coordinate offset of a packed instance
#[inline]
pub fn set_texture_offset(instance: &mut Mat4, offset: Vec2) {
    instance.w_axis.x = offset.x;
    instance.w_axis.y = offset.y;
}

/// Set the texture coordinate scale of a packed instance
#[inline]
pub fn set_texture_scale(instance: &mut Mat4, scale: Vec2) {
    instance.w_axis.z = scale.x;
    instance.w_axis.w = scale.y;
}
