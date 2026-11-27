//! Run with `cargo run --example lorenz_advection`.
//!
//! Particles follow the Lorenz velocity field. A fourth-order Runge–Kutta
//! integrator advances them at a fixed timestep, and their arrows point along
//! the local velocity.

use bevy::prelude::*;
use bevy_explicit_instances::{InstanceList, InstanceMaterial3d, pack_instance};

mod common;

const PARTICLES: usize = 2_400;
const COLORS: usize = 64;

#[derive(Component)]
struct Particles(Vec<Vec3>);

fn main() {
    common::app("Explicit instances · Lorenz particle advection")
        .add_systems(Startup, setup)
        .add_systems(FixedUpdate, advect)
        .run();
}

fn setup(
    mut commands: Commands,
    mut meshes: ResMut<Assets<Mesh>>,
    mut materials: ResMut<Assets<StandardMaterial>>,
    mut images: ResMut<Assets<Image>>,
) {
    common::spawn_scene(
        &mut commands,
        &mut meshes,
        &mut materials,
        Vec3::new(20.0, 17.0, 30.0),
        Vec3::new(0.0, 9.0, 0.0),
        65.0,
    );
    let texture = common::palette(
        &mut images,
        (0..COLORS).map(|i| Color::hsl(220.0 - 191.0 * i as f32 / (COLORS - 1) as f32, 0.86, 0.61)),
    );
    let mut position = Vec3::new(1.0, 1.0, 1.0);
    // Start on the attractor and sample the orbit over time to fill both lobes.
    for _ in 0..2_000 {
        position = rk4(position, 0.005);
    }
    let positions: Vec<_> = (0..PARTICLES)
        .map(|_| {
            for _ in 0..5 {
                position = rk4(position, 0.005);
            }
            position
        })
        .collect();
    let matrices = positions.iter().copied().map(matrix_at).collect();
    commands.spawn((
        Mesh3d(meshes.add(arrow_mesh())),
        InstanceMaterial3d(materials.add(StandardMaterial {
            base_color_texture: Some(texture),
            perceptual_roughness: 0.46,
            ..default()
        })),
        InstanceList::new(matrices),
        Particles(positions),
    ));
}

fn arrow_mesh() -> Mesh {
    let mut shaft = Cylinder::new(0.042, 0.52)
        .mesh()
        .resolution(8)
        .build()
        .translated_by(Vec3::Y * -0.16);
    let tip = Cone::new(0.115, 0.36)
        .mesh()
        .resolution(8)
        .build()
        .translated_by(Vec3::Y * 0.27);
    shaft
        .merge(&tip)
        .expect("arrow primitives have matching vertex attributes");
    shaft
}

fn advect(time: Res<Time<Fixed>>, mut batches: Query<(&mut Particles, &mut InstanceList)>) {
    let step = time.delta_secs() * 0.22;
    for (mut particles, mut instances) in &mut batches {
        for (position, instance) in particles.0.iter_mut().zip(instances.iter_mut()) {
            *position = rk4(rk4(*position, step), step);
            *instance = matrix_at(*position);
        }
    }
}

fn velocity(p: Vec3) -> Vec3 {
    let Vec3 { x, y, z } = p;
    Vec3::new(10.0 * (y - x), x * (28.0 - z) - y, x * y - (8.0 / 3.0) * z)
}

fn rk4(position: Vec3, dt: f32) -> Vec3 {
    let a = velocity(position);
    let b = velocity(position + a * (0.5 * dt));
    let c = velocity(position + b * (0.5 * dt));
    let d = velocity(position + c * dt);
    position + (a + 2.0 * b + 2.0 * c + d) * (dt / 6.0)
}

fn y_up(v: Vec3) -> Vec3 {
    Vec3::new(v.x, v.z, -v.y)
}

fn matrix_at(position: Vec3) -> Mat4 {
    let direction = y_up(velocity(position));
    let rotation = direction.try_normalize().map_or(Quat::IDENTITY, |axis| {
        Quat::from_rotation_arc(Vec3::Y, axis)
    });
    let speed = (direction.length() / 320.0).clamp(0.0, 1.0);
    pack_instance(
        0.44 * y_up(position),
        rotation,
        Vec3::new(1.0, 0.45 + 0.65 * speed, 1.0),
        common::palette_uv((speed * (COLORS - 1) as f32) as usize, COLORS),
        Vec2::ZERO,
    )
}
