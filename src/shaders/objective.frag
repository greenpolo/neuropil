#version 300 es
precision highp float;
// Label projected through the depth window. Integrate along each cable segment so
// shared endpoints have the same brightness as the middle of a branch.
flat in vec4 line, profile, blur;
flat in vec4 colour;
flat in float cluster;
uniform float mip;
out vec4 result;
// One optical section holds at most ~2.2 um of label along z: a smooth minimum against that depth.
float section(float v,float k){float T=2.2*k,q=v/T;return v/pow(1.+q*q*q,1./3.);}
float hash(vec2 p){vec3 h=fract(p.xyx*vec3(.1031,.11369,.13787));h+=dot(h,h.yzx+19.19);return fract((h.x+h.y)*h.z);}
// Standard normal CDF (logistic fit, |error| < 2e-4).
float Phi(float x){return 1./(1.+exp(-1.5976*x-.07056*x*x*x));}
// A uniform disc of radius r (unit density) seen through a Gaussian blur s: a soft edge while sharp,
// an energy-matched Gaussian once the blur exceeds the disc. Integral pi r^2 either way.
float disc(float rho,float r,float s){
  float edge=Phi((r-rho)/s)*r*r/(r*r+s*s);
  float g=s*s+.25*r*r;
  return mix(edge,r*r/(2.*g)*exp(-rho*rho/(2.*g)),smoothstep(.45,1.1,s/max(r,.001)));
}
void main(){
  vec2 P=gl_FragCoord.xy;
  float k=profile.w, kind=blur.z, sigma=profile.z;
  vec2 d=P-line.xy, axis=line.zw-line.xy;
  float len2=dot(axis,axis), len=sqrt(len2);
  float value;
  if(kind==1.){
    // Continuous chord through an irregular soma, minus an eccentric nucleus.
    // Broaden the silhouette at depth without onion rings from z quadrature.
    float R=profile.x, seed=blur.w;
    float theta=atan(d.y,d.x);
    float rho=length(d)*(1.+.109*cos(2.*theta+seed)+.07*cos(3.*theta-seed)+.039*sin(5.*theta+seed));
    vec2 u=d/R;
    float rhoN=length(d+.13*R*vec2(cos(seed),sin(seed)));
    float grain=.72+.36*hash(floor(u*11.+seed))+.2*hash(floor(u*26.+seed));
    float chord=2.*R*sqrt(max(.08,1.-.92*rho*rho/(R*R)));
    if(mip>.5){
      // The brightest optical section through a soma holds only a section's depth of label (~2.2 um),
      // so a soma is no brighter per pixel than its proximal dendrites; caps above and below the
      // (indicator-free) nucleus keep its centre partly filled.
      value=section(chord,k)*disc(rho,R,sigma)*(1.-.5*blur.y*disc(rhoN,.74*R,sigma));
    }else{
      float cyto=chord*disc(rho,R,sigma);
      float core=1.48*R*sqrt(max(.08,1.-1.68*rhoN*rhoN/(R*R)))*disc(rhoN,.74*R,sigma);
      value=max(0.,cyto-blur.y*core);
    }
    value*=mix(grain,1.,smoothstep(.06,.2,sigma/R));
  }else if(cluster>.5){
    // A synaptic tag cluster (a PSD ~0.3 um across) is below the resolution, so its image is the
    // PSF, widened a little by the cluster's own size; its brightness is its fluorophore count.
    vec2 c=kind==5.?line.zw:line.xy;
    float r=max(profile.x,profile.y);
    float s2=max(sigma*sigma+.25*r*r,.32);
    vec2 e=P-c;
    value=.5*k*r*r*exp(-.5*dot(e,e)/s2)/(2.*s2);
  }else if(len<1e-3||kind==5.){
    // Bead (bouton, punctum, spine head): a sphere, projected and blurred.
    vec2 c=kind==5.?line.zw:line.xy;
    float r=max(profile.x,profile.y);
    float s=sigma;
    // A sphere's column is a dome: flat core, soft shoulder, normalised to the sphere's volume.
    float core=.5*r;
    float s2=max(s*s+.09*r*r,.32), sh=sqrt(s2);
    float x=max(0.,length(P-c)-core)/sh;
    value=4./3.*r*r*r*exp(-.5*x*x)/(core*core+2.*s2+2.5066283*core*sh);
  }else{
    // Cable: a cylinder's chord profile (flat core, soft shoulders) blurred across, an erf along, so
    // collinear segments sum to a seamless line.
    float along=dot(d,axis)/len;
    float t=clamp(along/len,0.,1.);
    float r=mix(profile.x,profile.y,t)*blur.x;
    float across=abs(d.x*axis.y-d.y*axis.x)/len;
    if(mip>.5){
      // Maximum projection: segments meet by taking the larger value, so each is a capsule (distance
      // to the segment) with the cable's peak profile, and joints stay seamless without summing.
      float dist=length(d-axis*t);
      float core=.42*r;
      float s=sqrt(max(sigma*sigma+.0784*r*r,.32));
      float x=max(0.,dist-core)/s;
      result=colour*section(3.14159265*r*r*exp(-.5*x*x)/(2.*core+2.5066283*s),k)/k;
      return;
    }
    float core=.42*r;
    float s=sqrt(max(sigma*sigma+.0784*r*r,.32));
    float x=max(0.,across-core)/s;
    float shape=exp(-.5*x*x)/(2.*core+2.5066283*s);
    value=3.14159265*r*r*shape*(Phi(along/s)-Phi((along-len)/s));
  }
  // Column density of each channel's label, in micrometres.
  result=colour*value/k;
}
