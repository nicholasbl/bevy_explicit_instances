//! Run with `cargo run --example color_cubes`.

use bevy::{
    camera::{primitives::Aabb, visibility::NoAutoAabb},
    prelude::*,
};
use bevy_explicit_instances::{InstanceList, InstanceMaterial3d, pack_instance};

mod common;

const SIDE: usize = 100;
const COLORS: usize = 256;
const SPACING: f32 = 0.32;
const CUBE_SIZE: f32 = 0.22;

fn main() {
    common::app("Explicit instances · 10,000 color-changing cubes")
        .add_systems(Startup, setup)
        .add_systems(Update, animate_colors)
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
        Vec3::new(22.0, 24.0, 27.0),
        Vec3::ZERO,
        65.0,
    );
    let texture = common::palette(
        &mut images,
        (0..COLORS).map(|i| Color::hsl(360.0 * i as f32 / COLORS as f32, 0.78, 0.60)),
    );
    let matrices = (0..SIDE * SIDE)
        .map(|i| {
            let x = (i % SIDE) as f32 - (SIDE - 1) as f32 * 0.5;
            let z = (i / SIDE) as f32 - (SIDE - 1) as f32 * 0.5;
            let altitude = 0.14 + 0.68 * (0.12 * x).cos().powi(2) * (0.11 * z).sin().powi(2);
            let position = Vec3::new(x * SPACING, altitude, z * SPACING);
            pack_instance(
                position,
                Quat::IDENTITY,
                Vec3::ONE,
                color_at(position, 0.0),
                Vec2::ZERO,
            )
        })
        .collect();
    let half_width = ((SIDE - 1) as f32 * SPACING + CUBE_SIZE) * 0.5;
    commands.spawn((
        Mesh3d(meshes.add(Cuboid::from_length(CUBE_SIZE))),
        InstanceMaterial3d(materials.add(StandardMaterial {
            base_color_texture: Some(texture),
            perceptual_roughness: 0.60,
            ..default()
        })),
        InstanceList::new(matrices),
        // Only the UVs change, so this bound also covers every future frame.
        Aabb::from_min_max(
            Vec3::new(-half_width, 0.0, -half_width),
            Vec3::new(half_width, 1.0, half_width),
        ),
        NoAutoAabb,
    ));
}

fn animate_colors(time: Res<Time>, mut batches: Query<&mut InstanceList>) {
    for mut batch in &mut batches {
        for matrix in batch.iter_mut() {
            matrix.w_axis.x = color_at(matrix.x_axis.truncate(), time.elapsed_secs()).x;
        }
    }
}

fn color_at(position: Vec3, time: f32) -> Vec2 {
    let phase = (0.035 * position.xz().length() - 0.22 * time
        + 0.12 * (0.32 * position.x + 0.25 * position.z).sin())
    .rem_euclid(1.0);
    common::palette_uv((phase * COLORS as f32) as usize, COLORS)
}
