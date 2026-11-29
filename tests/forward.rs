use std::{
    thread,
    time::{Duration, Instant},
};

use bevy::{
    app::PluginsState,
    asset::RenderAssetUsages,
    camera::{RenderTarget, ScalingMode, primitives::Aabb},
    core_pipeline::{
        prepass::DepthPrepass,
        tonemapping::{DebandDither, Tonemapping},
    },
    light::NotShadowCaster,
    mesh::MeshCompressionArgs,
    prelude::*,
    render::{
        gpu_readback::{Readback, ReadbackComplete},
        pipelined_rendering::PipelinedRenderingPlugin,
        render_resource::{Extent3d, TextureDimension, TextureFormat, TextureUsages},
    },
    window::ExitCondition,
    winit::WinitPlugin,
};
use bevy_explicit_instances::{
    ExplicitInstancesPlugin, InstanceBounds, InstanceList, InstanceMaterial3d, pack_instance,
    set_position,
};

const WIDTH: u32 = 128;
const HEIGHT: u32 = 64;

#[derive(Default, Resource)]
struct Pixels(Vec<u8>);

impl Pixels {
    fn at(&self, x: f32, y: f32) -> [u8; 3] {
        let column = ((x + 4.0) * WIDTH as f32 / 8.0) as usize;
        let row = ((2.0 - y) * HEIGHT as f32 / 4.0) as usize;
        let offset = (row * WIDTH as usize + column) * 4;
        self.0
            .get(offset..offset + 3)
            .map(|rgb| rgb.try_into().unwrap())
            .unwrap_or_default()
    }
}

#[test]
#[ignore = "requires a GPU adapter"]
fn forward_instancing_with_standard_material() {
    let mut app = App::new();
    app.add_plugins(
        DefaultPlugins
            .set(ImagePlugin::default_nearest())
            .set(WindowPlugin {
                primary_window: None,
                exit_condition: ExitCondition::DontExit,
                ..default()
            })
            .disable::<WinitPlugin>()
            .disable::<PipelinedRenderingPlugin>(),
    )
    .add_plugins(ExplicitInstancesPlugin)
    .insert_resource(ClearColor(Color::BLACK))
    .init_resource::<Pixels>();
    while app.plugins_state() == PluginsState::Adding {
        thread::sleep(Duration::from_millis(5));
    }
    app.finish();
    app.cleanup();

    let world = app.world_mut();
    let mut target = Image::new_target_texture(WIDTH, HEIGHT, TextureFormat::Rgba8UnormSrgb, None);
    target.texture_descriptor.usage |= TextureUsages::COPY_SRC;
    let target = world.resource_mut::<Assets<Image>>().add(target);
    world.spawn(Readback::texture(target.clone())).observe(
        |event: On<ReadbackComplete>, mut pixels: ResMut<Pixels>| {
            pixels.0.clone_from(&event.data);
        },
    );
    world.spawn((
        Camera3d::default(),
        DepthPrepass,
        RenderTarget::Image(target.into()),
        Transform::from_xyz(0.0, 0.0, 10.0),
        Projection::Orthographic(OrthographicProjection {
            scaling_mode: ScalingMode::Fixed {
                width: 8.0,
                height: 4.0,
            },
            ..OrthographicProjection::default_3d()
        }),
        Tonemapping::None,
        DebandDither::Disabled,
        Msaa::Off,
    ));

    let atlas = |left: [u8; 4], right: [u8; 4]| {
        Image::new(
            Extent3d {
                width: 2,
                height: 1,
                depth_or_array_layers: 1,
            },
            TextureDimension::D2,
            [left, right].concat(),
            TextureFormat::Rgba8UnormSrgb,
            RenderAssetUsages::default(),
        )
    };
    let mut images = world.resource_mut::<Assets<Image>>();
    let opaque_atlas = images.add(atlas([255, 0, 0, 255], [0, 255, 0, 255]));
    let masked_atlas = images.add(atlas([0, 0, 255, 255], [0, 0, 255, 0]));
    let mut materials = world.resource_mut::<Assets<StandardMaterial>>();
    let opaque_material = materials.add(StandardMaterial {
        base_color_texture: Some(opaque_atlas),
        unlit: true,
        ..default()
    });
    let masked_material = materials.add(StandardMaterial {
        base_color_texture: Some(masked_atlas),
        alpha_mode: AlphaMode::Mask(0.5),
        unlit: true,
        ..default()
    });
    let lit_material = materials.add(StandardMaterial::default());
    let mut meshes = world.resource_mut::<Assets<Mesh>>();
    let indexed = meshes.add(Rectangle::new(0.9, 0.9));
    let mut nonindexed = Mesh::from(Rectangle::new(0.9, 0.9));
    nonindexed.duplicate_vertices();
    let nonindexed = meshes.add(nonindexed);
    let angled_normal = meshes.add(
        Mesh::from(Rectangle::new(0.9, 0.9))
            .rotated_by(Quat::from_rotation_y(0.8))
            .compressed_mesh(&MeshCompressionArgs::regular())
            .unwrap(),
    );

    let tile = |x, u| {
        pack_instance(
            Vec3::new(x, 0.0, 0.0),
            Quat::IDENTITY,
            Vec3::ONE,
            Vec2::new(u, 0.0),
            Vec2::new(0.5, 1.0),
        )
    };
    // The list's origin is outside the frustum. Its union bounds are inside.
    let opaque_batch = world
        .spawn((
            Mesh3d(indexed),
            InstanceMaterial3d(opaque_material),
            InstanceList::new(vec![tile(-23.0, 0.0), tile(-21.0, 0.5)]),
            InstanceBounds::Explicit(Aabb::from_min_max(
                Vec3::new(-23.5, -0.5, -0.5),
                Vec3::new(-20.5, 0.5, 0.5),
            )),
            Transform::from_xyz(20.0, 1.0, 0.0),
        ))
        .id();
    world.spawn((
        Mesh3d(nonindexed),
        InstanceMaterial3d(masked_material.clone()),
        InstanceList::new(vec![tile(1.0, 0.0), tile(3.0, 0.5)]),
        Transform::from_xyz(0.0, 1.0, 0.0),
    ));
    let light = world
        .spawn(DirectionalLight {
            illuminance: 3_000.0,
            ..default()
        })
        .id();
    let rotation = Quat::from_rotation_z(0.35);
    let scale = Vec3::new(0.45, 1.1, 1.7);
    world.spawn((
        Mesh3d(angled_normal.clone()),
        InstanceMaterial3d(lit_material.clone()),
        InstanceList::new(vec![pack_instance(
            Vec3::ZERO,
            rotation,
            scale,
            Vec2::ZERO,
            Vec2::ONE,
        )]),
        Transform::from_xyz(-1.0, -1.0, 0.0),
    ));
    world.spawn((
        Mesh3d(angled_normal),
        MeshMaterial3d(lit_material),
        Transform::from_xyz(1.0, -1.0, 0.0)
            .with_rotation(rotation)
            .with_scale(scale),
    ));

    wait_for_frame(&mut app, |p| {
        let instanced_lit = p.at(-1.0, -1.0);
        let ordinary_lit = p.at(1.0, -1.0);
        p.at(-3.0, 1.0) == [255, 0, 0]
            && p.at(-1.0, 1.0) == [0, 255, 0]
            && p.at(1.0, 1.0) == [0, 0, 255]
            && p.at(3.0, 1.0) == [0, 0, 0]
            && p.at(0.0, 1.0) == [0, 0, 0]
            && ordinary_lit[0] > 20
            && instanced_lit
                .iter()
                .zip(ordinary_lit)
                .all(|(&a, b)| a.abs_diff(b) <= 2)
    });

    let mut batch = app
        .world_mut()
        .get_mut::<InstanceList>(opaque_batch)
        .unwrap();
    set_position(&mut batch[0], Vec3::new(-22.0, 0.0, 0.0));
    wait_for_frame(&mut app, |p| {
        p.at(-3.0, 1.0) == [0, 0, 0] && p.at(-2.0, 1.0) == [255, 0, 0]
    });
    app.world_mut().entity_mut(opaque_batch).despawn();
    wait_for_frame(&mut app, |p| {
        p.at(-2.0, 1.0) == [0, 0, 0]
            && p.at(-1.0, 1.0) == [0, 0, 0]
            && p.at(1.0, 1.0) == [0, 0, 255]
    });

    let world = app.world_mut();
    world.entity_mut(light).insert((
        DirectionalLight {
            illuminance: 3_000.0,
            shadow_maps_enabled: true,
            ..default()
        },
        Transform::from_rotation(Quat::from_rotation_y(-0.55)),
    ));
    let mut meshes = world.resource_mut::<Assets<Mesh>>();
    let receiver = meshes.add(Rectangle::new(7.0, 0.8));
    let blocker = meshes.add(Rectangle::new(0.75, 0.8));
    let white = world
        .resource_mut::<Assets<StandardMaterial>>()
        .add(StandardMaterial::default());
    world.spawn((
        Mesh3d(receiver),
        InstanceMaterial3d(white),
        InstanceList::new_empty(1),
        NotShadowCaster,
    ));
    let blockers = world
        .spawn((
            Mesh3d(blocker),
            InstanceMaterial3d(masked_material),
            InstanceList::new(vec![tile(-2.0, 0.0), tile(0.0, 0.5)]),
            Transform::from_xyz(0.0, 0.0, 2.0),
            NotShadowCaster,
        ))
        .id();
    let samples = |p: &Pixels| [p.at(-0.77, 0.0)[0], p.at(1.23, 0.0)[0], p.at(2.8, 0.0)[0]];
    wait_for_frame(&mut app, |p| {
        let [opaque, cutout, reference] = samples(p);
        reference > 40 && opaque.abs_diff(reference) <= 3 && cutout.abs_diff(reference) <= 3
    });
    app.world_mut()
        .entity_mut(blockers)
        .remove::<NotShadowCaster>();
    wait_for_frame(&mut app, |p| {
        let [shadow, cutout, reference] = samples(p);
        reference > 40 && shadow.saturating_add(18) < reference && cutout.abs_diff(reference) <= 3
    });
}

fn wait_for_frame(app: &mut App, matches: impl Fn(&Pixels) -> bool) {
    let deadline = Instant::now() + Duration::from_secs(20);
    while Instant::now() < deadline {
        app.update();
        let pixels = app.world().resource::<Pixels>();
        if matches(pixels) {
            return;
        }
        thread::sleep(Duration::from_millis(5));
    }
    let pixels = app.world().resource::<Pixels>();
    let samples = [-3.0, -2.0, -1.0, 0.0, 1.0, 3.0].map(|x| pixels.at(x, 1.0));
    let lit = [-1.0, 1.0].map(|x| pixels.at(x, -1.0));
    let shadow = [-0.77, 1.23, 2.8].map(|x| pixels.at(x, 0.0));
    panic!(
        "Unexpected frame colors. Atlas row: {samples:?}. Lit pair: {lit:?}. Shadow row: {shadow:?}"
    );
}
