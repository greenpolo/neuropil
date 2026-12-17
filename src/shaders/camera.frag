#version 300 es
precision highp float;
// Optical stack display: fluorescence in false colour, or transmitted light through a
// Golgi-Cox impregnation. Photon noise is evaluated before the LUT.
uniform sampler2D image;
uniform vec2 size, pixels;
uniform vec4 clearZone;
uniform float light, zoom, compact, inspect, frame, exposure, halo, haloLod, photons;
uniform vec3 channels[4];
uniform vec4 gains;
in vec2 uv;
out vec4 outColor;
float hash(vec2 p){vec3 h=fract(p.xyx*vec3(.1031,.11369,.13787));h+=dot(h,h.yzx+19.19);return fract((h.x+h.y)*h.z);}
vec3 hash3(vec2 p){vec3 q=fract(p.xyx*vec3(.1031,.103,.0973));q+=dot(q,q.yxz+33.33);return fract((q.xxy+q.yzz)*q.zyx);}
float noise(vec2 p){vec2 i=floor(p),f=fract(p); f=f*f*(3.-2.*f);return mix(mix(hash(i),hash(i+vec2(1,0)),f.x),mix(hash(i+vec2(0,1)),hash(i+1.),f.x),f.y);}
void main(){
  vec2 xy=vec2(uv.x,1.-uv.y)*size;
  vec2 d=abs(xy-clearZone.xy)-clearZone.zw;
  float blank=smoothstep(-32.,mix(88.,131.,smoothstep(930.,1290.,size.x)),length(max(d,0.))+min(max(d.x,d.y),0.));
  float nav=smoothstep(34.,mix(122.,95.,compact),xy.y);
  float foot=smoothstep(17.,90.,size.y-xy.y);
  float transit=mix(.126+.874*blank,1.,inspect)*(.12+.88*nav)*(.34+.66*foot);
  transit=mix(transit,1.,smoothstep(0.,.6,zoom));
  ivec2 px=ivec2(gl_FragCoord.x,pixels.y-gl_FragCoord.y);
  vec2 at=(vec2(px)+.5)/vec2(textureSize(image,0));
  // Four channels: jRGECO1a, GCaMP6f, PSD-95 tag, gephyrin tag (or DAB, Fast Blue, Fast Red).
  vec4 sharp=texelFetch(image,px,0);
  vec4 scattered=.55*textureLod(image,at,haloLod)+.45*textureLod(image,at,haloLod+1.6);
  vec4 signal=(sharp+halo*scattered)*exposure;
  float mottling=noise(xy*.006)*.56+noise(xy*.024)*.27+noise(xy*.073)*.17;
  float field=length(uv-.5);
  // Photon statistics: shot noise on everything the pixel collects, plus ~1.5 e- read noise.
  vec4 g=vec4(0);
  for(int i=0;i<2;i++)g+=vec4(hash3(gl_FragCoord.xy+vec2(frame*17.31+float(i)*3.17,frame*7.73-float(i)*11.9)),
    hash(gl_FragCoord.yx*1.37+vec2(frame*5.1+float(i)*9.7,float(i)*2.3)));
  g=(g-1.)*2.44949;
  if(light<.5){
    // Autofluorescence (strongest in the blue band) and the camera offset, then a soft-knee LUT.
    // Each channel gets its own LUT (soft knee, then its hue), and the channels are merged by screen
    // blending, as an imaging package composites them: a saturated channel keeps its own colour.
    vec3 auto=vec3(.024,.042,.077)+vec3(.032,.052,.083)*mottling;
    vec4 electrons=(signal+.03+.05*vec4(.3,.5,1.,.2)*mottling)*photons;
    vec4 counted=signal+sqrt(electrons+2.25)/photons*g;
    vec4 y=1.-exp(-max(counted,0.)*gains*1.56);
    vec3 keep=(1.-y.x*channels[0])*(1.-y.y*channels[1])*(1.-y.z*channels[2])*(1.-y.w*channels[3]);
    vec3 rgb=auto+(1.-auto)*(1.-keep)*transit;
    outColor=vec4(rgb-field*field*.034,1.);
  }else{
    vec3 slide=vec3(.984,.979,.96)-vec3(.049,.067,.036)*mottling;
    // Beer-Lambert through the deposit's optical density (and the cleft's chromogens).
    vec3 od=signal.x*channels[0]+signal.y*channels[1]+signal.z*channels[2]+signal.w*channels[3];
    vec3 rgb=slide*mix(vec3(1),exp(-od*1.53),transit);
    rgb+=sqrt(rgb*photons+2.25)/photons*g.xyz;
    outColor=vec4(rgb-field*field*.034,1.);
  }
}
