// left to right, LP style to allow for future beam pruning
// need to account for unknown bases (wilcard bases N) 
// this is very memory inefficient I know, but it doesn't hurt for now
// indexing is much faster than repeated calls so we always precompute

#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <fenv.h>
#include <math.h>
#include <float.h>
#ifdef __clang__
#pragma STDC FENV_ACCESS ON
#endif
_Static_assert(DBL_MANT_DIG == 53 && FLT_EVAL_METHOD == 0, "requires binary64");

enum { LIMIT=4096, LOOP=30, OFFSET=40000 };
typedef int (*Hairpin)(unsigned,unsigned,int,int,const char*,void*);
typedef int (*Interior)(unsigned,unsigned,unsigned,unsigned,int,int,int,int,void*);
typedef int (*Stem)(unsigned,int,int,void*);
static const int left[] = {0,2,3,3,4,1,4}, right[] = {0,3,2,4,3,4,1}, rev[] = {0,2,1,4,3,6,5};
static int pair[5][5], ml_closing, ml_branch;
static int16_t small[7][7][15625], hair[LIMIT+1][7][25], stem[7][6][6];
static int16_t inside[31][31][7][7][625];
static const double *down, *up;

static void wildcards(int16_t *table, int len) {
    for (int stride = 1; stride < len; stride *= 5)
        for (int block = 0; block < len; block += 5 * stride)
            for (int k = block; k < block+stride; k++) {
                int best = table[k+stride];
                for (int c=2; c<=4; c++)
                    if (table[k+c*stride] > best) best = table[k+c*stride];
                table[k] = best;
            }
}

static void raise_max(int16_t *out, const int16_t *src, int n, int first) {
    for (int k=0; k<n; k++) if (first || out[k]<src[k]) out[k]=src[k];
}

int initialize(void *par, Hairpin hp, Interior il, Stem ext, Stem ml,
               int close, int delta, const double *lo, const double *hi) {
    volatile double tiny = DBL_MIN;
    if (tiny * 0.5 == 0 || fegetround() != FE_TONEAREST) return -1;
    ml_closing = close;
    ml_branch = delta;
    down = lo+OFFSET;
    up = hi+OFFSET;
    for (int t=1; t<=6; t++) {
        pair[left[t]][right[t]] = t;
        for (int a=1; a<=5; a++) for (int b=1; b<=5; b++) {
            int x = a==5 ? -1 : a, y = b==5 ? -1 : b;
            int e = ext(t,x,y,par);
            if (ml(t,x,y,par)-e != delta || e != (int16_t)e) return -2;
            stem[t][a][b] = e;
        }
        for (int b=1; b<=5; b++) wildcards(stem[t][b],5);
        for (int b=0; b<=5; b++) {
            stem[t][0][b] = stem[t][1][b];
            for (int a=2; a<=4; a++)
                if (stem[t][a][b]>stem[t][0][b]) stem[t][0][b] = stem[t][a][b];
        }
        for (int size=3; size<=LIMIT; size++) {
            if (size==3 || size==4 || size==6) {
                int span = 1;
                for (int k=0; k<size; k++) span *= 5;
                for (int word=0; word < (1 << (2*size)); word++) {
                    char loop[9] = {0};
                    int index = 0;
                    loop[0] = "NACGU"[left[t]];
                    loop[size+1] = "NACGU"[right[t]];
                    for (int k=0; k<size; k++) {
                        int code = 1 + ((word >> (2*k)) & 3);
                        loop[k+1] = "NACGU"[code];
                        index = 5*index + code;
                    }
                    int e = hp(size,t,1+(word&3),1+(word >> (2*size-2)),loop,par);
                    if (e != (int16_t)e) return -3;
                    small[size][t][index] = e;
                }
                wildcards(small[size][t],span);
            } else {
                for (int a=1; a<=4; a++) for (int b=1; b<=4; b++) {
                    int e = hp(size,t,a,b,NULL,par);
                    if (e != (int16_t)e) return -4;
                    hair[size][t][a*5+b] = e;
                }
                wildcards(hair[size][t],25);
            }
        }
        for (int r=1; r<=6; r++) for (int x=0; x<=LOOP; x++) for (int y=0; y<=LOOP-x; y++) {
            int16_t *tab = inside[x][y][t][r];
            for (int a=1; a<=4; a++) for (int b=1; b<=4; b++)
                for (int c=1; c<=4; c++) for (int d=1; d<=4; d++) {
                    int e = il(x,y,t,r,a,b,c,d,par);
                    if (e != (int16_t)e) return -5;
                    tab[((a*5+b)*5+c)*5+d] = e;
                }
            wildcards(tab,625);
        }
    }
    for (int t=1; t<=6; t++) {
        for (int d=3; d<=6; d++) raise_max(small[d][0],small[d][t],15625,t==1);
        for (int d=3; d<=LIMIT; d++) raise_max(hair[d][0],hair[d][t],25,t==1);
        for (int d=0; d<=5; d++) raise_max(stem[0][d],stem[t][d],6,t==1);
        for (int x=0; x<=LOOP; x++) for (int y=0; y<=LOOP-x; y++) {
            for (int r=1; r<=6; r++)
                raise_max(inside[x][y][t][0],inside[x][y][t][r],625,r==1);
            for (int r=0; r<=6; r++)
                raise_max(inside[x][y][0][r],inside[x][y][t][r],625,t==1);
        }
    }
    return 0;
}

enum { FREE = -1, INSIDE_CUT = -2 };
typedef struct { int col, side, mate, target; } Site;
enum { HAIRPIN, INTERIOR, CLOSING, BRANCH, EXTERIOR };
typedef struct { int kind, i, j, start, count, child, var[8], stride[8]; } Factor;
typedef struct {
    int n, vars, closed, nf, scale;
    const Site *sites;
    const Factor *factors;
    const int *costs, *ex_start;
    const double *hints;
} Problem;
typedef struct { int j, child, value; } Pin;
typedef struct { double z; int i; } State;
typedef struct { State *items; int count; } Beam;

static inline void emit(Beam *b, int i, double z) {
    if (z != 0.) b->items[b->count++] = (State){z, i};
}

enum { RING = LOOP+2 };
typedef struct {
    int s[LIMIT+2];
    int cut_ends[LIMIT+1];
    int head[LIMIT], link[LIMIT];
    short next[5][LIMIT+1];
    Pin hp[LIMIT], il[LIMIT], ml[LIMIT], ex[LIMIT];
    double powers[LIMIT+1];
    double one[LIMIT], many[LIMIT];
    double exterior[LIMIT];
    double br[LIMIT];
    int cumulative[LIMIT+1], outside[LIMIT];
    const double *hint;
    State pairs[LIMIT], *history;
    Beam multi[LIMIT];
    double *pending;
} Scratch;

static inline int prepare(const Problem *p, Scratch *w, const uint8_t *row) {
    int *s = w->s+1, total = 0;
    s[-1] = s[p->n] = 5;
    for (int i=0; i<p->n; i++) {
        Site pos = p->sites[i];
        int v = pos.mate == INSIDE_CUT ? 0 : row[pos.col];
        s[i] = pos.side == 0 ? v : (pos.side == 1 ? left[v] : right[v]);
        w->cut_ends[i+1] = w->cut_ends[i] + (pos.mate >= 0);
        w->hp[i].j = w->il[i].j = w->ml[i].j = w->ex[i].j = -1;
        w->head[i] = -1;
        w->one[i] = w->many[i] = w->br[i] = 0.;
        w->cumulative[i+1] = w->outside[i] = 0;
    }
    for (int a=0; a<p->nf; a++) {
        const Factor *f = p->factors+a;
        int at = f->start;
        for (int k=0; k<f->count; k++) at += row[f->var[k]] * f->stride[k];
        int e = p->costs[at];
        total += e;
        w->cumulative[f->i+1] += e;
        if (f->kind >= BRANCH) w->outside[f->i] = e;
        Pin v = {f->j, f->child, e};
        switch (f->kind) {
            case HAIRPIN: w->hp[f->i] = v; break;
            case INTERIOR: w->il[f->i] = v; break;
            case CLOSING: w->ml[f->i] = v; break;
            case BRANCH: v.value -= ml_branch; w->ex[f->i] = v; break;
            case EXTERIOR: w->ex[f->i] = v; break;
        }
    }
    if (p->hints)
        for (int i=0; i<p->n; i++) w->cumulative[i+1] += w->cumulative[i];
    return total;
}

static inline int hairpin(const int *s, int i, int j, int t) {
    int size = j-i-1;
    if (size==3 || size==4 || size==6) {
        int index = 0;
        for (int k=i+1; k<j; k++) index = index*5+s[k];
        return small[size][t][index];
    }
    return hair[size][t][s[i+1]*5+s[j-1]];
}

static inline void schedule(Scratch *w, int i, int j, int n) {
    if (j < n && j >= i+4) {
        w->link[i] = w->head[j];
        w->head[j] = i;
    }
}

static void seed(const Problem *p, Scratch *w) {
    const int n = p->n, *s = w->s+1;
    for (int a=1; a<=4; a++) {
        short *next = w->next[a];
        next[n] = n;
        for (int j=n-1; j>=0; j--)
            next[j] = p->sites[j].mate == FREE && pair[a][s[j]] ? j : next[j+1];
    }
    for (int i=0; i+4<n; i++) {
        Site pos = p->sites[i];
        if (pos.mate >= 0) schedule(w,i,pos.mate,n);
        else if (pos.mate == FREE)
            schedule(w,i,s[i] ? w->next[s[i]][i+4] : pos.target,n);
    }
}

static inline void extend(const Problem *p, Scratch *w, const double *weight,
                          int i, int j, double z) {
    const int n=p->n, *s=w->s+1;
    const int inner = pair[s[j]][s[i]], inner_mismatch = 5*s[i-1]+s[j+1];
    for (int h=i-1; h>=0 && h>=i-1-LOOP; h--) {
        Site pos = p->sites[h];
        if (pos.mate >= 0) break;
        if (pos.mate != FREE) continue;
        int x=i-h-1, last=j+1+LOOP-x;
        const short *next=w->next[s[h]];
        int r=s[h] ? next[j+1] : (pos.target>j ? pos.target : n);
        for (; r<n && r<=last; r=s[h] ? next[r+1] : n) {
            if (w->cut_ends[r] != w->cut_ends[j+1]) break;
            int y=r-j-1, outer=pair[s[h]][s[r]];
            int outer_mismatch=(5*s[h+1]+s[r-1])*25;
            int e=w->il[h].j==r && w->il[h].child==i*n+j ? w->il[h].value :
                  inside[x][y][outer][inner][outer_mismatch+inner_mismatch];
            w->pending[(r%RING)*n+h] += weight[e]*w->powers[x+y+2]*z;
        }
    }
}

static inline Beam complete(const Problem *p, Scratch *w, const double *weight, int j) {
    const int n=p->n, *s=w->s+1;
    double *pending=w->pending+(j%RING)*n;
    Beam paired={w->pairs,0};
    for (int i=w->head[j], link; i>=0; i=link) {
        link=w->link[i];
        int t=pair[s[i]][s[j]], size=j-i+1;
        double z=pending[i];
        pending[i]=0.;
        if (p->sites[i].mate==j) {
            z=w->powers[size];
        } else {
            if (s[i]) schedule(w,i,w->next[s[i]][j+1],n);
            if (w->cut_ends[j]==w->cut_ends[i+1]) {
                int e=w->hp[i].j==j ? w->hp[i].value : hairpin(s,i,j,t);
                z += weight[e]*w->powers[size];
            }
            if (size>=12 && w->many[i+1]!=0.) {
                int e=w->ml[i].j==j ? w->ml[i].value :
                      ml_closing+ml_branch+stem[rev[t]][s[j-1]][s[i+1]];
                z += weight[e]*w->powers[2]*w->many[i+1];
            }
        }
        if (p->hints && p->sites[i].target==j && w->hint[i]>0.) {
            int e=w->cumulative[j+1]-w->cumulative[i]-w->outside[i];
            if (e>=-OFFSET && e<=OFFSET) {
                double lower=down[e]*w->powers[size]/w->hint[i];
                if (z<lower) z=lower;
            }
        }
        emit(&paired,i,z);
    }
    return paired;
}

static inline void join(Scratch *w, int k, double br) {
    Beam prev=w->multi[k-1];
    for (int b=0; b<prev.count; b++)
        w->many[prev.items[b].i] += br*prev.items[b].z;
}

static inline int can_open(const Problem *p, const int *s, int i) {
    return p->sites[i].mate == FREE && (s[i] || p->sites[i].side == 1);
}

static inline void finish_multi(const Problem *p, Scratch *w, int j, double unpaired) {
    const int *s=w->s+1;
    Beam b={w->history+j*(j-1)/2,0};
    double lead=0.;
    for (int i=j; i>=1; i--) {
        lead=w->br[i]+(p->sites[i].mate<0 ? w->powers[1]*lead : 0.);
        w->br[i]=0.;
        if (!can_open(p,s,i-1)) continue;
        w->one[i]=lead+(unpaired ? unpaired*w->one[i] : 0.);
        emit(&b,i,w->one[i]+w->many[i]);
    }
    w->multi[j]=b;
}

static double partition(const Problem *p, Scratch *w, const double *weight) {
    const int n=p->n, *s=w->s+1;
    double *Q=w->exterior;
    const double step=ldexp(1.,-p->scale);
    w->powers[0]=1.;
    for (int a=1; a<=n; a++) w->powers[a]=w->powers[a-1]*step;
    memset(w->pending,0,(size_t)n*(n<RING?n:RING)*sizeof(double));
    seed(p,w);
    for (int j=0; j<n; j++) {
        Beam paired=complete(p,w,weight,j);
        if (p->closed && j==n-1) {
            for (int a=0; a<paired.count; a++)
                if (paired.items[a].i==0) return paired.items[a].z;
            return 0.;
        }
        double unpaired=p->sites[j].mate<0 ? step : 0.;
        double q=unpaired ? unpaired*(j?Q[j-1]:1.) : 0.;
        if (!unpaired) memset(w->many,0,(j+1)*sizeof(double));
        else if (unpaired!=1.) for (int i=1; i<j; i++) w->many[i]*=unpaired;
        for (int a=0; a<paired.count; a++) {
            int k=paired.items[a].i, t=pair[s[k]][s[j]];
            double z=paired.items[a].z;
            int e=w->ex[k].j==j ? w->ex[k].value : stem[t][s[k-1]][s[j+1]];
            q += weight[e]*z*(k?Q[k-1]:1.);
            if (!k || j==n-1) continue;
            extend(p,w,weight,k,j,z);
            double br=w->br[k]=weight[e+ml_branch]*z;
            join(w,k,br);
        }
        if (j+1<n) finish_multi(p,w,j,unpaired);
        if (p->hints && w->hint[n+j]>0.) {
            int i=p->ex_start[j], e=w->cumulative[j+1]-w->cumulative[i];
            if (e>=-OFFSET && e<=OFFSET) {
                double lower=(i?Q[i-1]:1.)*down[e]*w->powers[j-i+1]/w->hint[n+j];
                if (q<lower) q=lower;
            }
        }
        Q[j]=q;
    }
    return Q[n-1];
}

enum { UPPER, RANK, ZLO, ZHI };
static double bound(const Problem *p, Scratch *w, const uint8_t *row, int mode) {
    int e = prepare(p,w,row);
    double z = partition(p,w,mode == ZHI ? up : down);
    if (mode >= ZLO) return z;
    if (mode == RANK) {
        if (!(z > 1e-250 && z < 1e250)) return NAN;
        return -e / 61.63207755 - log(z) - p->n*p->scale*log(2.);
    }
    if (!(z > 0.) || !isfinite(z) || e < -OFFSET) return 1.;
    double v = nextafter(up[e > OFFSET ? OFFSET : e] / z, INFINITY);
    if (p->scale) v = nextafter(ldexp(v, -p->scale*p->n), INFINITY);
    return v < 1. ? v : 1.;
}

static Scratch *allocate(int n) {
    Scratch *w=malloc(sizeof(Scratch));
    if (!w) return NULL;
    w->cut_ends[0]=w->cumulative[0]=0;
    w->history=malloc((size_t)n*(n-1)/2*sizeof(State));
    w->pending=malloc((size_t)n*(n<RING?n:RING)*sizeof(double));
    if (!w->history || !w->pending) {
        free(w->history); free(w->pending); free(w); return NULL;
    }
    return w;
}

int evaluate(const Problem *p, int nr, const uint8_t *rows, int threads, int mode, double *out) {
    int failed = 0;
    if ((double)nr*p->n*p->n < 14000.) threads = 1;
    #pragma omp parallel num_threads(threads) reduction(|:failed)
    {
        int was = fegetround();
        Scratch *w = allocate(p->n);
        int direction = mode == ZHI ? FE_UPWARD : FE_DOWNWARD;
        volatile double tiny = DBL_MIN, unit = 1., half = DBL_EPSILON * .5;
        int ok = w && was != -1 && !fesetround(direction) && fegetround() == direction;
        ok = ok && tiny * .5 > 0. && ((unit + half > unit) == (mode == ZHI));
        int chunk = nr/threads < 16 || p->n > 250 ? 1 : 8;
        #pragma omp for schedule(dynamic,chunk)
        for (int i=0; i<nr; i++)
            if (ok) {
                if (p->hints) w->hint = p->hints + (size_t)i*2*p->n;
                out[i] = bound(p,w,rows+(size_t)i*p->vars,mode);
            }
        failed |= !ok;
        if (was != -1 && fesetround(was)) failed = 1;
        if (w) { free(w->history); free(w->pending); free(w); }
    }
    return failed;
}
