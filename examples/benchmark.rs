//! Updates 200,000 cubes every frame. Run with cargo run --release --example benchmark.

use std::time::Instant;

use bevy::{
    camera::primitives::Aabb,
    camera_controller::free_camera::{FreeCamera, FreeCameraPlugin},
    core_pipeline::prepass::DepthPrepass,
    prelude::*,
    window::PresentMode,
};
use bevy_explicit_instances::{
    ExplicitInstancesPlugin, InstanceBounds, InstanceList, InstanceMaterial3d, pack_instance,
    set_position,
};

const COLUMNS: usize = 500;
const ROWS: usize = 400;
const COUNT: usize = COLUMNS * ROWS;
const SPACING: f32 = 0.14;

fn main() {
    App::new()
        .insert_resource(Settings::from_args())
        .init_resource::<Measurements>()
        .add_plugins((
            DefaultPlugins.set(WindowPlugin {
                primary_window: Some(Window {
                    title: "200,000 moving cubes".into(),
                    resolution: (1280, 800).into(),
                    present_mode: PresentMode::AutoNoVsync,
                    ..default()
                }),
                ..default()
            }),
            ExplicitInstancesPlugin,
            FreeCameraPlugin,
        ))
        .add_systems(Startup, setup)
        .add_systems(First, measure)
        .add_systems(Update, animate)
        .run();
}

#[derive(Resource)]
struct Settings {
    automatic: bool,
    fixed_bounds: bool,
    shadows: bool,
    depth_prepass: bool,
    warmup: usize,
    frames: usize,
}

impl Settings {
    fn from_args() -> Self {
        let mut settings = Self {
            automatic: false,
            fixed_bounds: false,
            shadows: false,
            depth_prepass: false,
            warmup: 120,
            frames: 360,
        };
        let mut args = std::env::args().skip(1);
        while let Some(arg) = args.next() {
            match arg.as_str() {
                "--automatic" => settings.automatic = true,
                "--fixed-bounds" => settings.fixed_bounds = true,
                "--shadows" => settings.shadows = true,
                "--depth-prepass" => settings.depth_prepass = true,
                "--warmup" | "--frames" => {
                    let count = args
                        .next()
                        .and_then(|value| value.parse::<usize>().ok())
                        .unwrap_or_else(|| panic!("{arg} requires a frame count"));
                    if arg == "--warmup" {
                        settings.warmup = count;
                    } else {
                        assert!(count > 0, "--frames must be positive");
                        settings.frames = count;
                    }
                }
                _ => panic!("Unknown benchmark argument {arg}"),
            }
        }
        assert!(
            !settings.automatic || !settings.fixed_bounds,
            "--fixed-bounds applies to explicit instancing"
        );
        settings
    }
}

#[derive(Clone, Copy, Component)]
struct Motion(Vec2);

impl Motion {
    fn at(index: usize) -> Self {
        let x = (index % COLUMNS) as f32 - (COLUMNS - 1) as f32 * 0.5;
        let y = (index / COLUMNS) as f32 - (ROWS - 1) as f32 * 0.5;
        Self(Vec2::new(x, y) * SPACING)
    }

    fn position(self, phase: f32) -> Vec3 {
        let wave = (self.0.x * 0.26 + self.0.y * 0.19 + phase).sin();
        self.0.extend(4.0 * wave)
    }
}

#[derive(Resource)]
struct BatchMotion(Vec<Motion>);

fn setup(
    mut commands: Commands,
    mut meshes: ResMut<Assets<Mesh>>,
    mut materials: ResMut<Assets<StandardMaterial>>,
    settings: Res<Settings>,
) {
    let mut camera = commands.spawn((
        Camera3d::default(),
        Transform::from_xyz(0.0, 0.0, 100.0),
        FreeCamera::default(),
        Msaa::Off,
    ));
    if settings.depth_prepass {
        camera.insert(DepthPrepass);
    }
    commands.spawn((
        DirectionalLight {
            illuminance: 9_000.0,
            shadow_maps_enabled: settings.shadows,
            ..default()
        },
        Transform::from_rotation(Quat::from_rotation_y(0.5)),
    ));

    let mesh = meshes.add(Cuboid::from_length(0.11));
    let material = materials.add(Color::srgb(0.10, 0.68, 0.90));
    let motions: Vec<_> = (0..COUNT).map(Motion::at).collect();
    if settings.automatic {
        commands.spawn_batch(motions.into_iter().map(move |motion| {
            (
                Mesh3d(mesh.clone()),
                MeshMaterial3d(material.clone()),
                Transform::from_translation(motion.position(0.0)),
                motion,
            )
        }));
    } else {
        let matrices = motions
            .iter()
            .map(|motion| {
                pack_instance(
                    motion.position(0.0),
                    Quat::IDENTITY,
                    Vec3::ONE,
                    Vec2::ZERO,
                    Vec2::ONE,
                )
            })
            .collect();
        commands.insert_resource(BatchMotion(motions));
        let mut batch = commands.spawn((
            Mesh3d(mesh),
            InstanceMaterial3d(material),
            InstanceList::new(matrices),
        ));
        if settings.fixed_bounds {
            let half = Vec3::new(COLUMNS as f32 * SPACING, ROWS as f32 * SPACING, 9.0) * 0.5;
            batch.insert(InstanceBounds::Explicit(Aabb::from_min_max(-half, half)));
        }
    }
    println!(
        "Benchmarking {COUNT} instances in {} mode, shadows {}, depth prepass {}, warmup {} frames",
        if settings.automatic {
            "automatic"
        } else if settings.fixed_bounds {
            "explicit with fixed bounds"
        } else {
            "explicit with automatic bounds"
        },
        settings.shadows,
        settings.depth_prepass,
        settings.warmup,
    );
}

#[derive(Default, Resource)]
struct Measurements {
    start: Option<Instant>,
    frame_number: usize,
    update_ms: f64,
    frame_times: Vec<f64>,
    update_times: Vec<f64>,
}

fn measure(
    mut run: ResMut<Measurements>,
    settings: Res<Settings>,
    mut exit: MessageWriter<AppExit>,
) {
    let now = Instant::now();
    let Some(previous) = run.start.replace(now) else {
        return;
    };
    if run.frame_number >= settings.warmup {
        let update = run.update_ms;
        run.frame_times
            .push((now - previous).as_secs_f64() * 1000.0);
        run.update_times.push(update);
    }
    run.frame_number += 1;
    if run.frame_times.len() == settings.frames {
        let (frame_mean, frame_p95) = summary(&mut run.frame_times);
        let (update_mean, update_p95) = summary(&mut run.update_times);
        println!(
            "{} frames | frame {:.2} ms mean, {:.2} ms p95 ({:.1} FPS) | CPU animation {:.2} ms mean, {:.2} ms p95",
            settings.frames,
            frame_mean,
            frame_p95,
            1000.0 / frame_mean,
            update_mean,
            update_p95,
        );
        exit.write(AppExit::Success);
    }
}

fn summary(times: &mut [f64]) -> (f64, f64) {
    times.sort_unstable_by(f64::total_cmp);
    let mean = times.iter().sum::<f64>() / times.len() as f64;
    let p95 = times[((times.len() as f64 * 0.95).ceil() as usize - 1).min(times.len() - 1)];
    (mean, p95)
}

fn animate(
    mut run: ResMut<Measurements>,
    motion: Option<Res<BatchMotion>>,
    mut explicit: Query<&mut InstanceList>,
    mut automatic: Query<(&Motion, &mut Transform)>,
) {
    let before = Instant::now();
    let phase = run.frame_number as f32 * 0.035;
    if let Some(motion) = motion {
        for mut batch in &mut explicit {
            for (instance, motion) in batch.iter_mut().zip(&motion.0) {
                set_position(instance, motion.position(phase));
            }
        }
    } else {
        for (motion, mut transform) in &mut automatic {
            transform.translation = motion.position(phase);
        }
    }
    run.update_ms = before.elapsed().as_secs_f64() * 1000.0;
}
