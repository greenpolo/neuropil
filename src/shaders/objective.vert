#version 300 es
precision highp float;
// Idealised optical section stack. Project the 3D cables once with a continuous axial
// sensitivity window instead of scattering light from every plane across the image.
layout(location=0) in vec4 a;
layout(location=1) in vec4 b;
layout(location=2) in vec4 detail;
layout(location=3) in vec4 clock;
uniform vec2 origin, lag, tail;
uniform float z, focus, scale, time, dose, age, hover, zoom, transmission, inspect, bright, widthZ, mip;
uniform vec3 point;
uniform vec2 size;
uniform vec4 stain[10];
uniform float response[10], emission[10], density[8];
flat out vec4 line, profile, blur;
flat out vec4 colour;
flat out float cluster;
const vec2 corners[4]=vec2[](vec2(0,-1),vec2(0,1),vec2(1,-1),vec2(1,1));
void hide(){gl_Position=vec4(2,2,2,1);}
void main(){
  float s=detail.z, kind=detail.w, phase=clock.x, life=clock.y;
  int label=int(detail.x);
  float zMid=.5*(a.z+b.z)+z;
  float dz=abs(zMid-focus);
  float width=widthZ;
  // Fluorescence is a maximum-intensity projection of a stack of thin optical sections: everything
  // inside the stack is seen at its in-focus sharpness; the stack's ends roll off. Brightfield sums.
  float h=mip>.5?dz/(.75*width):dz/width;
  // Past here a cable is too dim (and, summed, too blurred) to see; a soma still shows a little further out.
  if(h>(mip>.5?(kind==1.?2.2:2.):(kind==1.?2.95:2.6))){hide();return;}
  float weight=mip>.5?exp(-.5*h*h*h*h):exp(-.5*h*h);
  float f=zoom>0.?exp(zoom*3.35):1.;
  float k=scale*f;
  float s0=.155*emission[label]/520.;
  float sigma=(s0+(mip>.5?.04:.18)*h*h)*k;
  float growth=1.;
  if(life<0.) growth=smoothstep(.02,.24,abs(fract(phase+time*(.004-.009*life))-.5));
  if(life>0.) growth=smoothstep(max(.01,life-.5),life+.12,dose*1.15);
  if(growth<.01){hide();return;}
  vec3 p=a.xyz, q=mix(p,b.xyz,growth);
  float factor=1.;
  if(kind==5.||kind==2.) {
    float swell=1.+.12*dose;
    q=p+(q-p)*swell;
    factor=1.+.115*dose;
  }
  if(kind==5.)p=q;
  // Each endpoint follows its own cable distance; shared forks stay welded.
  float t=clamp((s-6.)/134.,0.,1.);
  vec2 pos=mix(mix(origin,lag,t),mix(lag,tail,t),t);
  float t0=clamp((s-clock.z-6.)/134.,0.,1.);
  vec2 start=mix(mix(origin,lag,t0),mix(lag,tail,t0),t0);
  // Telecentric: lateral position does not depend on depth.
  vec2 A=(p.xy+start)*scale;
  vec2 B=(q.xy+pos)*scale;
  if(zoom>0.){
    vec2 pivot=scale*point.xy;
    vec2 centre=mix(pivot,.5*size,smoothstep(0.,.51,zoom));
    A=centre+(A-pivot)*f;
    B=centre+(B-pivot)*f;
  }
  float rA=a.w*k*factor, rB=b.w*k*factor;
  float reach=(kind==1.?1.4:1.)*max(rA,rB)+2.55*max(sigma,.6)+.5;
  vec2 dir=B-A;dir=dot(dir,dir)<.0001?vec2(1,0):normalize(dir);
  vec2 uv=corners[gl_VertexID];
  vec2 screen=mix(A,B,uv.x)+reach*((uv.x*2.-1.)*dir+uv.y*vec2(dir.y,-dir.x));
  gl_Position=vec4(screen/size*2.-1.,0,1);
  line=vec4(A,B);
  profile=vec4(rA,rB,sigma,k);
  // Calcium indicators are kept out of the nucleus (a large one in MSNs); a plain FP would fill it, and
  // a Golgi deposit fills the whole soma.
  blur=vec4(growth,bright>.5?0.:response[label]>0.?.9:.17,kind,phase);
  float delay=kind==3.?s*.001:s*.00048;
  float dt=age-delay;
  float flash=dt<=0.?0.:exp(-dt*2.65)*(1.-exp(-dt*29.));
  // Which channel (fluorophore or chromogen) this label lands in.
  vec4 dye=stain[label];
  if(life>0.)dye=mix(dye,stain[8],.56);
  if(kind==0.&&s>14.)dye=mix(dye,stain[8],.12*dose*smoothstep(14.,40.,s));
  // A tagged synaptic cluster (PSD-95, gephyrin) is smaller than the resolution: drawn as a point.
  cluster=(label==5||label==7)&&(kind==5.||a.xyz==b.xyz)?1.:0.;
  // In a maximum projection a soma's brightest section holds the same label per volume as a dendrite.
  float amount=mip>.5&&kind==1.?density[0]:density[int(kind)];
  // Calcium: indicator-labelled cells brighten when they fire, in their own colour.
  colour=weight*transmission*amount*dye*(detail.y+.17*hover+flash*response[label]);
}
