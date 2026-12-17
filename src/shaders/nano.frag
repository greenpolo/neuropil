#version 300 es
precision highp float;
flat in vec4 line,profile;
flat in vec4 colour;
flat in vec3 optics;
uniform vec2 size;
out vec4 result;
float hash(vec2 p){vec3 h=fract(p.xyx*vec3(.1031,.11369,.13787));h+=dot(h,h.yzx+19.19);return fract((h.x+h.y)*h.z);}
void main(){
  vec2 d=gl_FragCoord.xy-line.xy;
  vec2 axis=line.zw-line.xy;
  float along=clamp(dot(d,axis)/max(.001,dot(axis,axis)),0.,1.);
  float r=mix(profile.x,profile.y,along)*profile.w, sd=profile.z;
  float h=length(d-axis*along);
  float gain=1.;
  if(optics.x==1.){
    vec2 u=d/max(r,.001);
    float seed=optics.y;
    float theta=atan(u.y,u.x);
    h*=1.+.109*cos(2.*theta+seed)+.07*cos(3.*theta-seed)+.039*sin(5.*theta+seed);
    float grain=hash(floor(u*11.+seed));
    float nucleus=length(u+.18*vec2(cos(seed),sin(seed)));
    float cut=smoothstep(.33-sd*.025,.56+sd*.021,nucleus);
    float granules=hash(floor(u*26.+seed));
    gain=(.18+.75*cut+.24*grain+.22*granules)*(.9+.1*sin(13.*u.y+4.*sin(u.x*6.)+seed));
    gain+=.23*exp(-120.*(nucleus-.47)*(nucleus-.47));
    gain=mix(gain,.8,smoothstep(.8,8.,sd));
  }
  float width=sqrt(r*r*.49+sd*sd);
  float power=min(1.,r/width);
  float x=max(0.,h-r*.46)/(sd+r*.31);
  float psf=exp(-.5*x*x);
  if(optics.x==1.)psf=1.-smoothstep(r*.68-sd,r*1.01+sd*1.6,h);
  if(optics.x==6.)psf+=3.5*exp(-.5*pow(abs(h-r)/(sd+r*.045),2.));
  result=colour*gain*psf*pow(power,.86);
}
