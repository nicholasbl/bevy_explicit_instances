# bevy_explicit_instances

Draw a list of 3D instances with one entity, one mesh, and one Bevy
`StandardMaterial`. The plugin submits one direct instanced draw for each
visible batch in the relevant camera and shadow passes. Bevy 0.20 provides
the mesh assets, material bindings, lighting, and PBR fragment shader.

## Usage

Add `ExplicitInstancesPlugin` alongside Bevy's `DefaultPlugins` and run
this system in `Startup`:

```rust
use bevy::prelude::*;
use bevy_explicit_instances::{
    ExplicitInstancesPlugin, InstanceList, InstanceMaterial3d, pack_instance,
};

fn main() {
    App::new()
        .add_plugins((DefaultPlugins, ExplicitInstancesPlugin))
        .add_systems(Startup, setup)
        .run();
}

fn setup(
    mut commands: Commands,
    mut meshes: ResMut<Assets<Mesh>>,
    mut materials: ResMut<Assets<StandardMaterial>>,
) {
    let instances = [-1.0, 1.0].map(|x| {
        pack_instance(Vec3::X * x, Quat::IDENTITY, Vec3::ONE, Vec2::ZERO, Vec2::ONE)
    });
    commands.spawn((
        Mesh3d(meshes.add(Cuboid::default())),
        InstanceMaterial3d(materials.add(Color::srgb(0.18, 0.58, 0.88))),
        InstanceList::new(instances.to_vec()),
    ));
    commands.spawn(DirectionalLight {
        shadow_maps_enabled: true,
        ..default()
    });
    commands.spawn((
        Camera3d::default(),
        Transform::from_xyz(3.0, 2.0, 5.0).looking_at(Vec3::ZERO, Vec3::Y),
    ));
}
```

The entity transform places the batch in world space. Each packed `Mat4`
contains local position, a unit quaternion, scale, and UV offset and scale.
Use `set_position`, `InstanceList::set`, or mutable slice access to update a
batch. For per-instance colors, point each instance's UVs at a tile in the
shared material's base-color texture.

## Rendering and culling

- Static indexed and non-indexed meshes use forward PBR with opaque,
  alpha-masked, or alpha-to-coverage materials.
- Instances cast and receive shadows and can participate in the camera's
  `DepthPrepass`. Use Bevy's `NotShadowCaster` or `NotShadowReceiver` to opt
  out per batch.
- Blended transparency, deferred rendering, normal and motion-vector
  prepasses, skinning, morph targets, lightmaps, and screen-space
  transmission are outside the supported path.
- `InstanceBounds::Automatic` is the default. The plugin computes one
  culling bound per batch and updates it when the mesh or list changes.
- Use `InstanceBounds::Explicit(bounds)` when the full range of motion is
  known. Supply a conservative local-space Bevy `Aabb` that includes the mesh
  extents at every position. The plugin keeps Bevy's culling bound in sync
  with the component and skips rebuilding it after instance edits. Replace the
  component to change the bound. Instance edits still upload the list.
- Use Bevy's `NoFrustumCulling` marker to bypass frustum culling for a batch.

## Examples

| Command | Scene |
| --- | --- |
| `cargo run --release --example swirling_spheres` | 1,440 spheres moving through eight arms |
| `cargo run --release --example color_cubes` | 10,000 fixed cubes animated through a color atlas |
| `cargo run --release --example lorenz_advection` | 2,400 arrows aligned with the Lorenz velocity field |

Hold the right mouse button to look around. Use WASD to move, Q/E to change
elevation, and Shift to move faster.

## 200,000-instance benchmark

Each mode updates all 200,000 cube positions every frame using the same
mesh, material, initial camera, and motion. Keep the camera stationary to
compare runs.

```sh
cargo run --release --example benchmark
cargo run --release --example benchmark -- --fixed-bounds
cargo run --release --example benchmark -- --automatic
```

The default runs one explicit batch with automatic bounds. `--fixed-bounds`
supplies a bound for the full motion, and `--automatic` uses a Bevy entity per
cube with shared mesh and material handles. VSync, MSAA, shadow maps, and the
depth prepass are off by default. Depth testing is active. Add `--shadows`
or `--depth-prepass` to measure those passes. Use `--warmup N` and
`--frames N` to override the defaults of 120 warmup and 360 measured frames.

The benchmark prints mean and 95th-percentile frame intervals and CPU
animation time. Frame intervals include the rest of the app and its
interaction with the renderer. CPU animation time covers computing and
writing positions. The benchmark does not report GPU timestamps.

Run the offscreen GPU regression with
`cargo test --test forward -- --ignored` on a machine with a graphics adapter.
