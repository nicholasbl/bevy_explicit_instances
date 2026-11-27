import bevy_pbr::render::{
    mesh_functions,
    view_transformations::position_world_to_clip,
};
@if(PREPASS_PIPELINE)
import bevy_pbr::prepass::io::{Vertex, VertexOutput, decompress_vertex};
@else
import bevy_pbr::render::forward_io::{Vertex, VertexOutput, decompress_vertex};

struct Instance {
    @location(8) position: vec4<f32>,
    @location(9) rotation: vec4<f32>,
    @location(10) scale: vec4<f32>,
    @location(11) uv_transform: vec4<f32>,
}

fn rotate(q: vec4<f32>, v: vec3<f32>) -> vec3<f32> {
    let t = 2.0 * cross(q.xyz, v);
    return v + q.w * t + cross(q.xyz, t);
}

@vertex
fn vertex(input: Vertex, instance: Instance) -> VertexOutput {
    // Each draw binds its own mesh record at slot zero. The instance-rate
    // vertex stream supplies variation within the draw.
    let mesh_index = 0u;
    let local = decompress_vertex(input, mesh_index);
    let world_from_batch = mesh_functions::get_world_from_local(mesh_index);
    let scale = instance.scale.xyz;
    let q = instance.rotation;
    let batch_position = instance.position.xyz + rotate(q, local.position * scale);
    var out: VertexOutput;
    out.world_position = world_from_batch * vec4(batch_position, 1.0);
    out.position = position_world_to_clip(out.world_position.xyz);
    out.instance_index = mesh_index;

    @if(UNCLIPPED_DEPTH_ORTHO_EMULATION) {
        out.unclipped_depth = out.position.z;
        out.position.z = min(out.position.z, 1.0);
    }
    @if(VERTEX_NORMALS) {
        let reciprocal_scale = select(vec3(0.0), 1.0 / scale, scale != vec3(0.0));
        let batch_normal = rotate(q, local.normal * reciprocal_scale);
        out.world_normal = mesh_functions::mesh_normal_local_to_world(batch_normal, mesh_index);
    }
    @if(VERTEX_TANGENTS) {
        let handedness = select(-1.0, 1.0, scale.x * scale.y * scale.z >= 0.0);
        let batch_tangent = vec4(rotate(q, local.tangent.xyz * scale), local.tangent.w * handedness);
        out.world_tangent =
            mesh_functions::mesh_tangent_local_to_world(world_from_batch, batch_tangent, mesh_index);
    }
    @if(VERTEX_UVS_A)
    out.uv = local.uv * instance.uv_transform.zw + instance.uv_transform.xy;
    @if(VERTEX_UVS_B)
    out.uv_b = local.uv_b * instance.uv_transform.zw + instance.uv_transform.xy;
    @if(VERTEX_COLORS)
    out.color = local.color;
    return out;
}
