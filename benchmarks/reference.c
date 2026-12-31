// Complete Rasch marginal ML, same sufficient statistics and EM as Rust.
#define _POSIX_C_SOURCE 200809L
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

enum { K = 6, Q = 48, N = 253680 };
static double seconds(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec + t.tv_nsec * 1e-9;
}

static void invert(double a[K][K]) {
    for (int j=0; j<K; j++) {
        double pivot=a[j][j];
        if (!(pivot>0)) exit(2);
        for (int i=0; i<K; i++) if (i!=j) {
            double f=a[i][j]/pivot;
            for (int l=0; l<K; l++) if (l!=j) a[i][l]-=f*a[j][l];
        }
        for (int i=0; i<K; i++) if (i!=j) {
            a[i][j]/=-pivot;
            a[j][i]/=pivot;
        }
        a[j][j]=1/pivot;
    }
}

int main(void) {
    static unsigned char x[N][K];
    static double out[N];
    double t[Q], logw[Q];
    FILE *file=fopen("target/indicators.csv","r");
    char line[256];
    if (!file || !fgets(line,sizeof line,file)) return 2;
    for (int i=0; i<N; i++) {
        if (!fgets(line,sizeof line,file)) return 2;
        for (int j=0; j<K; j++) x[i][j]=line[2*j]-'0';
    }
    if (fgets(line,sizeof line,file)) return 2;
    fclose(file);
    file=fopen("target/grid.txt","r");
    for (int q=0; q<Q; q++)
        if (!file || fscanf(file,"%lf%lf",&t[q],&logw[q])!=2) return 2;
    fclose(file);
    double start=seconds();
    unsigned short *raw=malloc(N*sizeof(*raw));
    size_t totals[K]={0}, hist[K+1]={0};
    unsigned bad=0;
    if (!raw) return 2;
    for (int i=0; i<N; i++) {
        size_t s=0;
        for (int j=0; j<K; j++) {
            bad|=x[i][j];
            totals[j]+=x[i][j];
            s+=x[i][j];
        }
        raw[i]=s;
    }
    if (bad>1) return 2;
    for (int i=0; i<N; i++) hist[raw[i]]++;
    double b[K]={0}, post[K+1][Q], change=INFINITY;
    double neg[Q];
    for (int q=0; q<Q; q++) neg[q]=exp(-t[q]);
    for (int iter=0; ;iter++) {
        double counts[Q]={0};
        for (int q=0; q<Q; q++) {
            double base=logw[q];
            for (int j=0; j<K; j++) {
                double z=t[q]-b[j];
                base-=fmax(z,0)+log1p(exp(-fabs(z)));
            }
            for (int s=0; s<=K; s++) post[s][q]=base+s*t[q];
        }
        for (int s=0; s<=K; s++) {
            double top=-INFINITY, sum=0;
            for (int q=0; q<Q; q++) top=fmax(top,post[s][q]);
            for (int q=0; q<Q; q++) sum+=(post[s][q]=exp(post[s][q]-top));
            for (int q=0; q<Q; q++) counts[q]+=hist[s]*(post[s][q]/=sum);
        }
        if (change<=1e-12) break;
        if (iter==500) return 2;
        change=0;
        for (int j=0; j<K; j++) {
            double old=b[j];
            for (int it=0; it<50; it++) {
                double g=-(double)totals[j], h=0, odds=exp(b[j]);
                for (int q=0; q<Q; q++) {
                    double p=1/(1+odds*neg[q]);
                    g+=counts[q]*p;
                    h+=counts[q]*p*(1-p);
                }
                double d=fmax(-2,fmin(2,g/h));
                b[j]+=d;
                if (fabs(d)<1e-13) break;
            }
            change=fmax(change,fabs(old-b[j]));
        }
    }
    double eap[K+1]={0}, info[K][K]={{0}};
    for (int s=0; s<=K; s++) {
        double m[K]={0};
        for (int q=0; q<Q; q++) {
            double p[K], w=post[s][q];
            eap[s]+=w*t[q];
            for (int j=0; j<K; j++) {
                p[j]=1/(1+exp(b[j]-t[q]));
                m[j]+=w*p[j];
                info[j][j]+=hist[s]*w*p[j]*(1-p[j]);
            }
            for (int j=0; j<K; j++) for (int l=0; l<K; l++)
                info[j][l]-=hist[s]*w*p[j]*p[l];
        }
        for (int j=0; j<K; j++) for (int l=0; l<K; l++)
            info[j][l]+=hist[s]*m[j]*m[l];
    }
    invert(info);
    for (int i=0; i<N; i++) out[i]=eap[raw[i]];
    __asm__ volatile("" : : "r"(out) : "memory");
    free(raw);
    double elapsed=seconds()-start;
    for (int i=0; i<N; i++) {
        int s=0;
        for (int j=0;j<K;j++) s+=x[i][j];
        if (out[i]!=eap[s]) return 2;
    }
    printf("%.17g\n",elapsed);
    for (int j=0; j<K; j++) printf("%.17g\n",b[j]);
    for (int j=0; j<K; j++) printf("%.17g\n",sqrt(info[j][j]));
    for (int s=0; s<=K; s++) printf("%.17g\n",eap[s]);
}
