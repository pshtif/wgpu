#version 460

struct _5
{
    vec3 _m0;
    float _m1;
};

struct _7
{
    vec3 _m0;
    uint _m1;
    vec3 _m2;
    float _m3;
    _5 _m4;
};

layout(set = 0, binding = 0, std430) readonly buffer _11_10
{
    _7 _m0[];
} _10;

layout(set = 0, binding = 1, std140) uniform _14_13
{
    _7 _m0;
} _13;

layout(location = 0) out vec4 _31;

vec3 _18(_7 _17)
{
    return (_17._m2 * _17._m3) + (_17._m4._m0 * _17._m4._m1);
}

void main()
{
    _31 = vec4((_18(_7(_10._m0[0u]._m0, _10._m0[0u]._m1, _10._m0[0u]._m2, _10._m0[0u]._m3, _5(_10._m0[0u]._m4._m0, _10._m0[0u]._m4._m1))) + _18(_7(_13._m0._m0, _13._m0._m1, _13._m0._m2, _13._m0._m3, _5(_13._m0._m4._m0, _13._m0._m4._m1)))) + _18(_7(vec3(0.0), 0u, vec3(1.0), 1.0, _5(vec3(0.0), 0.0))), 1.0);
}

