#version 300 es
precision highp float;
layout(location=0) in vec4 a;
layout(location=1) in vec4 b;
layout(location=2) in vec4 detail;
layout(location=3) in vec4 clock;
uniform vec2 size, tilt;
uniform float time, dose, age, hover;
uniform float nanoScale, zoom, transmission;
uniform vec4 dyes[10];
uniform float response[10];
flat out vec4 line;
flat out vec4 profile;
flat out vec4 colour;
flat out vec3 optics;
const vec2 corners[4]=vec2[](vec2(0,-1),vec2(0,1),vec2(1,-1),vec2(1,1));
void main(){
  float s=detail.z, kind=detail.w, phase=clock.x, life=clock.y;
  float growth=1.;
  if(life<0.) growth=smoothstep(.02,.24,abs(fract(phase+time*(.004-.009*life))-.5));
  if(life>0.) growth=smoothstep(max(.01,life-.5),life+.12,dose*1.15);
  if(growth<.01){gl_Position=vec4(2,2,2,1);return;}
  vec3 p=a.xyz, q=mix(p,b.xyz,growth);
  float factor=1.;
  if(kind==5.||kind==2.) {
    float swell=1.+.12*dose;
    q=p+(q-p)*swell;
    factor=1.+.115*dose;
  }
  if(kind==5.)p=q;
  // The cleft reconstruction: its own sharp, near-isotropic rendering, tilted by the pointer.
  float dz=abs(.5*(p.z+q.z));
  float k=nanoScale*exp(-2.35*(1.-zoom));
  vec2 A=.5*size+k*(p.xy+tilt*p.z*2.4);
  vec2 B=.5*size+k*(q.xy+tilt*q.z*2.4);
  float blur=min((.028+.012*dz*dz)*k,10.);
  float sigma=sqrt(.225+blur*blur);
  float R=max(a.w,b.w)*k+sigma*2.65+1.;
  vec2 dir=B-A;dir=dot(dir,dir)<.0001?vec2(1,0):normalize(dir);
  vec2 uv=corners[gl_VertexID];
  vec2 screen=mix(A,B,uv.x)+R*((uv.x*2.-1.)*dir+uv.y*vec2(dir.y,-dir.x));
  gl_Position=vec4(screen/size*2.-1.,0,1);
  line=vec4(A,B);
  profile=vec4(a.w*k*factor,b.w*k*factor,sigma,growth);
  float attenuation=1./(1.+dz*dz*.049);
  float delay=kind==3.?s*.001:s*.00048;
  float dt=age-delay;
  float flash=dt<=0.?0.:exp(-dt*2.65)*(1.-exp(-dt*29.));
  int label=int(detail.x);
  vec4 dye=dyes[label];
  if(life>0.)dye=mix(dye,dyes[8],.56);
  if(kind==0.&&s>14.)dye=mix(dye,dyes[8],.12*dose*smoothstep(14.,40.,s));
  // Calcium: indicator-labelled cells brighten when they fire, in their own colour.
  colour=transmission*attenuation*dye*(detail.y+.17*hover+flash*response[label]);
  optics=vec3(kind,phase,flash);
}
