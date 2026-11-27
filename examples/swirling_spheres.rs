//! Run with `cargo run --example swirling_spheres`.

use std::f32::consts::TAU;

use bevy::prelude::*;
use bevy_explicit_instances::{InstanceList, InstanceMaterial3d, pack_instance, set_position};

mod common;

const ARMS: usize = 8;
const SPHERES_PER_ARM: usize = 180;

fn main() {
    common::app("Explicit instances · Swirling spheres")
        .add_systems(Startup, setup)
        .add_systems(Update, swirl)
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
        Vec3::new(16.0, 11.0, 20.0),
        Vec3::new(0.0, 5.5, 0.0),
        55.0,
    );
    let texture = common::palette(
        &mut images,
        (0..ARMS).map(|arm| Color::hsl(174.0 + 18.0 * arm as f32, 0.78, 0.62)),
    );
    let matrices = (0..ARMS * SPHERES_PER_ARM)
        .map(|i| {
            pack_instance(
                sphere_position(i, 0.0),
                Quat::IDENTITY,
                Vec3::splat(0.8 + (i % 11) as f32 * 0.04),
                common::palette_uv(i / SPHERES_PER_ARM, ARMS),
                Vec2::ZERO,
            )
        })
        .collect();
    commands.spawn((
        Mesh3d(meshes.add(Sphere::new(0.15).mesh().uv(14, 9))),
        InstanceMaterial3d(materials.add(StandardMaterial {
            base_color_texture: Some(texture),
            perceptual_roughness: 0.4,
            ..default()
        })),
        InstanceList::new(matrices),
    ));
}

fn swirl(time: Res<Time>, mut batches: Query<&mut InstanceList>) {
    let seconds = time.elapsed_secs();
    for mut batch in &mut batches {
        for (i, matrix) in batch.iter_mut().enumerate() {
            set_position(matrix, sphere_position(i, seconds));
        }
    }
}

fn sphere_position(index: usize, time: f32) -> Vec3 {
    let arm = (index / SPHERES_PER_ARM) as f32;
    let along = (index % SPHERES_PER_ARM) as f32 / SPHERES_PER_ARM as f32;
    let angle = TAU * (arm / ARMS as f32 + 1.45 * along) + time * (1.7 - 1.1 * along);
    let radius = 1.2 + along.sqrt() * 4.5 + 0.45 * (8.0 * along - 1.8 * time + arm).sin();
    let (sin, cos) = angle.sin_cos();
    Vec3::new(
        radius * cos,
        0.45 + 10.5 * along + 0.25 * (angle * 2.0).sin(),
        radius * sin,
    )
}
