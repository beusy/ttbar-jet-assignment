// Transform a block of measured events with the same real jet count. Nothing here reads labels.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <vector>
namespace {
struct Vec { double e,x,y,z; };
Vec add(Vec a,Vec b) {return {a.e+b.e,a.x+b.x,a.y+b.y,a.z+b.z};}
double transverse(Vec a) {return std::hypot(a.x,a.y);}
double norm2(Vec a) {return a.e*a.e-(a.x*a.x+a.y*a.y+a.z*a.z);}
double mass(Vec a) {return std::sqrt(std::max(0.,norm2(a)));}
double eta(Vec a) {return std::asinh(a.z/std::max(transverse(a),1e-9));}
double phi(Vec a) {return std::atan2(a.y,a.x);}
double delta_phi(double a) {return std::remainder(a,2*M_PI);}
double distance(double e1,double p1,double e2,double p2) {return std::hypot(e1-e2,delta_phi(p1-p2));}
Vec four(const double* x) {
    auto pt=x[0], px=pt*std::cos(x[2]), py=pt*std::sin(x[2]), pz=pt*std::sinh(x[1]);
    return {std::sqrt(x[3]*x[3]+(px*px+py*py+pz*pz)),px,py,pz};
}
float standard(double x,const double* mean,const double* scale,int c) {
    return float(std::clamp((x-mean[c])/scale[c],-5.,5.));
}
void pack_role(const double* xs,int n,const double* mu,const double* sd,float* out) {
    for(int k=0;k<n;++k)out[k]=standard(float(std::clamp(xs[k],-1000.,1000.)),mu,sd,k);
}
struct Pair {Vec w;double dr,pt,eta,phi,wp,wr,deta,asym,drlep;};
}
extern "C" int prepare(int N,int n,const int64_t* rows,const double* jet0,const double* lep0,const double* met0,
 const float* tag0,const uint8_t* valid0,const double* norm,float* jout,float* eout,float* edout,float* hout,float* lout){
    if(n<4||n>10)return -1;
    // Contiguous normalizer arrays: pairs of means/scales in jet,event,edge,H,L order.
    const double *jm=norm,*js=jm+22,*em=js+22,*es=em+7,*dm=es+7,*ds=dm+6;
    const double *hm=ds+6,*hs=hm+22,*lm=hs+22,*ls=lm+6;
    for(int k=0;k<N;++k){
        int64_t row=rows[k];const auto* le=lep0+row*5;const auto* met=met0+row*2;
        Vec lv=four(le);double mp=met[0],md=met[1]-le[2],q=le[4],mc=std::cos(md),mt=std::sqrt(std::max(0.,2*le[0]*mp*(1-mc)));
        const double evt[]={std::log1p(le[0]),le[1],std::log1p(le[3]),std::log1p(mp),std::sin(md),mc,std::log1p(mt)};
        for(int c=0;c<7;++c)*eout++=standard(evt[c],em,es,c);
        double nx=mp*std::cos(met[1]),ny=mp*std::sin(met[1]),den=lv.e*lv.e-lv.z*lv.z;
        double mu=(80.4*80.4-std::max(norm2(lv),0.))*.5+lv.x*nx+lv.y*ny;
        double disc=lv.e*std::sqrt(std::max(0.,mu*mu-den*mp*mp));
        Vec nu[2];for(int z=0;z<2;++z){double pz=(mu*lv.z+(z?disc:-disc))/den;nu[z]={std::hypot(mp,pz),nx,ny,pz};}
        std::array<Vec,10> j;double pt[10],et[10],ph[10],btag[10],logb[10];const float* t[10];const uint8_t* v[10];
        auto tag=[&](int i,int f){return std::clamp(v[i][f]?double(t[i][f]):.5,1e-4,1.-1e-4);};
        for(int i=0;i<n;++i){
            auto* x=jet0+(row*10+i)*4;t[i]=tag0+(row*10+i)*17;v[i]=valid0+(row*10+i)*17;
            pt[i]=x[0];et[i]=x[1];ph[i]=x[2];j[i]=four(x);
            const double vals[]={std::log1p(x[0]),x[1],std::log1p(x[3]),std::sin(x[2]-le[2]),std::cos(x[2]-le[2])};
            for(int c=0;c<5;++c)jout[c]=standard(vals[c],jm,js,c);
            for(int c=0;c<17;++c){
                int src=(q<0&&c==12)?13:((q<0&&c==13)?12:c);
                double val=t[i][src];
                if(c==11)val=(2*val-1)*q;
                if(c>=15)val*=q;
                jout[5+c]=v[i][src]?standard(val,jm,js,5+c):0.f;
                jout[22+c]=v[i][src];
            }jout+=39;
            btag[i]=tag(i,0);logb[i]=-std::log(btag[i]);
            Vec jl=add(j[i],lv);double res[2];for(int z=0;z<2;++z)res[z]=(mass(add(jl,nu[z]))-172.5)/25;
            double best=std::abs(res[0])<=std::abs(res[1])?res[0]:res[1];
            double ll[]={best*best,best,distance(le[1],le[2],et[i],ph[i]),mass(jl)/172.5,pt[i]/172.5,logb[i]};
            pack_role(ll,6,lm,ls,lout);lout+=6;
        }
        Pair pair[10][10]{};
        for(int u=0;u<n;++u)for(int x=u+1;x<n;++x){
            auto& p=pair[u][x];p.w=add(j[u],j[x]);p.pt=transverse(p.w);p.eta=eta(p.w);p.phi=phi(p.w);p.dr=distance(et[u],ph[u],et[x],ph[x]);p.wp=-std::log1p(-btag[u])-std::log1p(-btag[x]);p.wr=(mass(p.w)-80.4)/10;
            p.deta=std::abs(et[u]-et[x]);p.asym=std::abs(pt[u]-pt[x])/(pt[u]+pt[x]);p.drlep=distance(le[1],le[2],p.eta,p.phi);
        }
        for(int i=0;i<n;++i)for(int h=0;h<n;++h){
            if(i==h){std::fill(edout,edout+6,0.f);edout+=6;continue;}
            auto &p=pair[std::min(i,h)][std::max(i,h)];
            double d=ph[i]-ph[h];double ev[]={std::log1p(mass(p.w)),et[i]-et[h],std::sin(d),std::cos(d),p.dr,std::log(pt[i]/pt[h])};
            for(int c=0;c<6;++c)*edout++=standard(ev[c],dm,ds,c);
        }
        for(int b=0;b<n;++b)for(int u=0;u<n;++u)for(int x=u+1;x<n;++x){
            if(b==u||b==x)continue;
            auto &p=pair[u][x];Vec top=add(p.w,j[b]);double hr=(mass(top)-172.5)/20;
            double hh[22]={p.wr*p.wr,hr*hr,p.wp,p.wr,hr,p.dr,distance(p.eta,p.phi,et[b],ph[b]),
                p.pt/172.5,transverse(top)/172.5,pt[b]/172.5,p.deta,p.asym,p.drlep};
            int at=13;for(int f:{4,2}){hh[at++]=std::min(tag(u,f),tag(x,f));hh[at++]=std::max(tag(u,f),tag(x,f));hh[at++]=v[u][f]&&v[x][f];hh[at++]=v[u][f]||v[x][f];}
            hh[21]=logb[b];pack_role(hh,22,hm,hs,hout);hout+=22;
        }
    }return 0;
}
