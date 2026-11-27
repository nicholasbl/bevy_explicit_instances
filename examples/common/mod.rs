use bevy::{
    asset::RenderAssetUsages,
    camera_controller::free_camera::{FreeCamera, FreeCameraPlugin},
    color::ColorToPacked,
    core_pipeline::prepass::DepthPrepass,
    light::{CascadeShadowConfigBuilder, DirectionalLightShadowMap},
    prelude::*,
    render::render_resource::{Extent3d, TextureDimension, TextureFormat},
};
use bevy_explicit_instances::ExplicitInstancesPlugin;

pub fn app(title: &str) -> App {
    let mut app = App::new();
    app.add_plugins((
        DefaultPlugins.set(WindowPlugin {
            primary_window: Some(Window {
                title: title.into(),
                resolution: (1280, 800).into(),
                ..default()
            }),
            ..default()
        }),
        ExplicitInstancesPlugin,
        FreeCameraPlugin,
    ))
    .insert_resource(ClearColor(Color::srgb(0.025, 0.038, 0.070)))
    .insert_resource(GlobalAmbientLight {
        color: Color::srgb(0.68, 0.80, 1.0),
        brightness: 170.0,
        ..default()
    })
    .insert_resource(DirectionalLightShadowMap { size: 2048 });
    app
}

pub fn spawn_scene(
    commands: &mut Commands,
    meshes: &mut Assets<Mesh>,
    materials: &mut Assets<StandardMaterial>,
    eye: Vec3,
    target: Vec3,
    floor_size: f32,
) {
    commands.spawn((
        Camera3d::default(),
        DepthPrepass,
        FreeCamera {
            walk_speed: 7.0,
            run_speed: 22.0,
            ..default()
        },
        Transform::from_translation(eye).looking_at(target, Vec3::Y),
    ));
    commands.spawn((
        DirectionalLight {
            illuminance: 12_000.0,
            color: Color::srgb(1.0, 0.91, 0.78),
            shadow_maps_enabled: true,
            ..default()
        },
        CascadeShadowConfigBuilder {
            first_cascade_far_bound: 14.0,
            maximum_distance: floor_size * 1.5,
            ..default()
        }
        .build(),
        Transform::default().looking_to(Vec3::new(-0.65, -1.0, -0.4), Vec3::Y),
    ));
    commands.spawn((
        Mesh3d(meshes.add(Plane3d::default().mesh().size(floor_size, floor_size))),
        MeshMaterial3d(materials.add(StandardMaterial {
            base_color: Color::srgb(0.16, 0.20, 0.27),
            perceptual_roughness: 0.95,
            ..default()
        })),
    ));
    commands.spawn((
        Text::new("WASD  Move     Q/E  Elevation     Right mouse  Look     Shift  Sprint"),
        TextFont::from_font_size(15.0),
        TextColor(Color::srgb(0.85, 0.90, 0.98)),
        Node {
            position_type: PositionType::Absolute,
            left: px(20),
            bottom: px(18),
            ..default()
        },
    ));
}

pub fn palette(
    images: &mut Assets<Image>,
    colors: impl IntoIterator<Item = Color>,
) -> Handle<Image> {
    let data: Vec<u8> = colors
        .into_iter()
        .flat_map(|color| color.to_srgba().to_u8_array())
        .collect();
    images.add(Image::new(
        Extent3d {
            width: (data.len() / 4) as u32,
            height: 1,
            depth_or_array_layers: 1,
        },
        TextureDimension::D2,
        data,
        TextureFormat::Rgba8UnormSrgb,
        RenderAssetUsages::default(),
    ))
}

pub fn palette_uv(index: usize, width: usize) -> Vec2 {
    Vec2::new((index as f32 + 0.5) / width as f32, 0.5)
}
