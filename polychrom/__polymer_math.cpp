#include <stdio.h>
#include <stdlib.h>
#include <cstdlib>
#include <iostream>
#include <iomanip>
#include <cmath>
#include <vector>
#include <ctime>
#include <unordered_map>
#include <algorithm>

using namespace std;

struct point{
    double x,y,z;
    point operator + (const point &p) const {
        return point{x+p.x, y+p.y, z+p.z};
    }
    point operator - (const point &p) const {
        return point{x-p.x, y-p.y, z-p.z};
    }
/* cross product */
    point operator * (const point &p) const {
        return point{y*p.z - z*p.y,
                        z*p.x - x*p.z,
                        x*p.y - y*p.x};
    }
    point operator * (const double &d) const {
        return point{d*x, d*y, d*z};
    }

    point operator / (const double &d) const {
        return point{x/d, y/d, z/d};
    }
};


double *cross(double *v1, double *v2) {
    double *v1xv2 = new double[3];
    v1xv2[0]=-v1[2]*v2[1] + v1[1]*v2[2];
    v1xv2[1]=v1[2]*v2[0] - v1[0]*v2[2];
    v1xv2[2]=-v1[1]*v2[0] + v1[0]*v2[1];
    return v1xv2;
}

double *linearCombo(double *v1, double *v2, double s1, double s2) {
    double *c = new double[3];
    c[0]=s1*v1[0]+s2*v2[0];
    c[1]=s1*v1[1]+s2*v2[1];
    c[2]=s1*v1[2]+s2*v2[2];
    return c;
}

long int intersectValue(double *p1, double *v1, double *p2, double *v2) {
    int x=0;
    double *v2xp2 = cross(v2,p2), *v2xp1 = cross(v2,p1), *v2xv1 = cross(v2,v1);
    double *v1xp1 = cross(v1,p1), *v1xp2 = cross(v1,p2), *v1xv2 = cross(v1,v2);
    double t1 = (v2xp2[2]-v2xp1[2])/v2xv1[2];
    double t2 = (v1xp1[2]-v1xp2[2])/v1xv2[2];
    // Reject out-of-range and non-finite parameters. The negated form also
    // rejects NaN: a degenerate projected pair (parallel/collinear segments)
    // must not be counted as a crossing with an arbitrary sign.
    if(!(t1 >= 0 && t1 <= 1 && t2 >= 0 && t2 <= 1)) {
        delete[] v2xp2; delete[] v2xp1; delete[] v2xv1; delete[] v1xp1; delete[] v1xp2; delete[] v1xv2;
        return 0;
    }
    else {
        if(v1xv2[2]>=0) x=1;
        else x=-1;
    }
    double *inter1 = linearCombo(p1,v1,1,t1), *inter2 = linearCombo(p2,v2,1,t2);
    double z1 = inter1[2];
    double z2 = inter2[2];

    delete[] v2xp2; delete[] v2xp1; delete[] v2xv1; delete[] v1xp1; delete[] v1xp2; delete[] v1xv2;
    delete[] inter1; delete[] inter2;
    if(z1>=z2) return x;
    else return -x;
}

inline double sqr(double x){
    return x*x;
}

inline double dotProduct(point a, point b){
    return a.x*b.x+a.y*b.y+a.z*b.z;
}

// inline double dist1(int i,int j){
//     return sqrt(dotProduct((position1[i]-position1[j]),(position1[i]-position1[j])));
// }

// inline double dist2(int i,int j){
//     return sqrt(dotProduct((position2[i]-position2[j]),(position2[i]-position2[j])));
// }

inline double dist(point a,point b){
    return sqrt( (a.x-b.x)*(a.x-b.x)
                +(a.y-b.y)*(a.y-b.y)
                +(a.z-b.z)*(a.z-b.z));
}

// inline double dist(int i,int j){
//     return sqrt(dotProduct((position[i]-position[j]),(position[i]-position[j])));
// }


int intersect(point t1,point t2,point t3,point r1,point r2) {
    point A,B,C,D,n;

    double det,t,u,v,c1,d1,d2,d3;
    B = t2 - t1;
    C = t3 - t1;
    D = r2 - t1;
    A = r2 - r1;

    d1 = (B.y*C.z-C.y*B.z);
    d2 = (B.x*C.z-B.z*C.x);
    d3 = (B.x*C.y-C.x*B.y);
    det = A.x*d1-A.y*d2+A.z*d3;
    if (det == 0) return 0;
    if (det >0){
        t = D.x*d1-D.y*d2+D.z*d3;
        if (t<0 || t>det) return 0;
        u = A.x*(D.y*C.z-C.y*D.z)-A.y*(D.x*C.z-D.z*C.x)+A.z*(D.x*C.y-C.x*D.y);
        if (u<0 || u>det) return 0;
        v = A.x*(B.y*D.z-D.y*B.z)-A.y*(B.x*D.z-B.z*D.x)+A.z*(B.x*D.y-D.x*B.y);
        if (v<0 || v>det || (u+v)>det) return 0;
        //printf("\n%lf,%lf,%lf, ",t/det,u/det,v/det);
        n = B*C;
        c1 = dotProduct(r1-t1,n);
        if (c1>0) return 1;
        else return -1;
    }
    else {
        t = D.x*d1-D.y*d2+D.z*d3;
        if (t>0 || t<det) return 0;
        u = A.x*(D.y*C.z-C.y*D.z)-A.y*(D.x*C.z-D.z*C.x)+A.z*(D.x*C.y-C.x*D.y);
        if (u>0 || u<det) return 0;
        v = A.x*(B.y*D.z-D.y*B.z)-A.y*(B.x*D.z-B.z*D.x)+A.z*(B.x*D.y-D.x*B.y);
        if (v>0 || v<det || (u+v)<det) return 0;
        //printf("\n%lf,%lf,%lf, ",t/det,u/det,v/det);
        n = B*C;
        c1 = dotProduct(r1-t1,n);
        if (c1>0) return 1;
        else return -1;
    }
}



// ---- uniform grid over segment start points --------------------------------
//
// Conservative candidate lookup for triangle-vs-segment tests. A segment that
// intersects the deletion triangle has its start within
//   R = max(|p[j]-p[j-1]|, |p[j]-p[j+1]|) + (longest gridded segment)
// of the triangle apex (DESIGN.md, lemmas A/B). Segments longer than longLen
// go to an overflow list that is scanned on every query, so one long edge
// cannot inflate the cell size for the whole polygon.

static inline long long cellIndex(double x, double cell) {
    double q = floor(x / cell);
    if (!std::isfinite(q)) return 0;
    if (q > 4e18) q = 4e18;
    if (q < -4e18) q = -4e18;
    return (long long)q;
}

static inline unsigned long long hashCell(long long ix, long long iy) {
    return (unsigned long long)ix * 73856093ULL
         ^ (unsigned long long)iy * 19349663ULL;
}

static inline unsigned long long hashCell(long long ix, long long iy, long long iz) {
    return hashCell(ix, iy) ^ (unsigned long long)iz * 83492791ULL;
}

struct Grid3D {
    double cell;
    double longLen;
    double maxGridLen;
    unordered_map<unsigned long long, vector<int> > buckets;
    vector<unsigned long long> keyOf;
    vector<char> isOverflow;
    vector<int> overflow;

    void build(int n, const vector<point>& pts, double cell_, double longLen_) {
        cell = cell_;
        longLen = longLen_;
        maxGridLen = 0;
        buckets.clear();
        overflow.clear();
        keyOf.assign(n, 0);
        isOverflow.assign(n, 0);
        for (int i = 0; i < n; i++) {
            double len = dist(pts[i], pts[(i + 1) % n]);
            if (len > longLen) {
                isOverflow[i] = 1;
                overflow.push_back(i);
            } else {
                if (len > maxGridLen) maxGridLen = len;
                unsigned long long k = hashCell(cellIndex(pts[i].x, cell),
                                               cellIndex(pts[i].y, cell),
                                               cellIndex(pts[i].z, cell));
                keyOf[i] = k;
                buckets[k].push_back(i);
            }
        }
    }

    // Raise the length bound for a gridded segment whose start did not move.
    // Callers pass only lengths <= longLen; longer ones must use move() so
    // they are reclassified into the overflow list.
    void noteLength(double len) {
        if (len > maxGridLen) maxGridLen = len;
    }

    // Move a gridded start to its current cell (or to overflow if its segment
    // is now longer than the grid bound).  The two incident segments of a
    // deleted vertex can each grow to at most maxdist/2, so the length must be
    // reclassified here rather than folded into maxGridLen.
    void move(int idx, const point& p, double len) {
        if (isOverflow[idx]) return;  // already scanned on every query
        unsigned long long oldKey = keyOf[idx];
        vector<int>& oldBucket = buckets[oldKey];
        oldBucket.erase(std::remove(oldBucket.begin(), oldBucket.end(), idx), oldBucket.end());
        if (oldBucket.empty()) buckets.erase(oldKey);
        if (len > longLen) {
            isOverflow[idx] = 1;
            overflow.push_back(idx);
            return;
        }
        if (len > maxGridLen) maxGridLen = len;
        unsigned long long k = hashCell(cellIndex(p.x, cell),
                                       cellIndex(p.y, cell),
                                       cellIndex(p.z, cell));
        keyOf[idx] = k;
        buckets[k].push_back(idx);
    }

    // false means the query block is too large (or the ratio is not finite);
    // the caller falls back to a full scan. The ratio is checked in double
    // before any integer cast: a finite radius/cell above 2^63 is undefined
    // and would otherwise turn into LLONG_MIN, which passes a q <= 2 test.
    bool query(const point& c, double radius, vector<int>& out) const {
        if (!(cell > 0)) return false;
        double qd = ceil(radius / cell);
        if (!(qd >= 0 && qd <= 2)) return false;
        long long q = (long long)qd;
        long long cx = cellIndex(c.x, cell);
        long long cy = cellIndex(c.y, cell);
        long long cz = cellIndex(c.z, cell);
        for (long long dx = -q; dx <= q; dx++) {
            for (long long dy = -q; dy <= q; dy++) {
                for (long long dz = -q; dz <= q; dz++) {
                    unordered_map<unsigned long long, vector<int> >::const_iterator it =
                        buckets.find(hashCell(cx + dx, cy + dy, cz + dz));
                    if (it != buckets.end()) {
                        out.insert(out.end(), it->second.begin(), it->second.end());
                    }
                }
            }
        }
        return true;
    }
};

int _gridSelftestCpp(double *datax, double *datay, double *dataz, int N,
                     double cell, double radius, int moves, int seed, double longLen) {
    if (N <= 0 || cell <= 0 || radius < 0) return 0;
    vector<point> p(N);
    for (int i = 0; i < N; i++) {
        p[i].x = datax[i];
        p[i].y = datay[i];
        p[i].z = dataz[i];
    }
    Grid3D g;
    g.build(N, p, cell, longLen > 0 ? longLen : 1e300);
    unsigned int st = (unsigned int)seed + 1u;
    for (int t = 0; t < moves && N >= 3; t++) {
        st = st * 1664525u + 1013904223u;
        int m = 1 + (int)(st % (unsigned int)(N - 2));
        p[m] = (p[m - 1] + p[m + 1]) * 0.5;
        g.move(m, p[m], dist(p[m], p[(m + 1) % N]));
    }
    int missing = 0;
    vector<int> out;
    for (int j = 0; j < N; j++) {
        out.clear();
        if (!g.query(p[j], radius, out)) {
            // The query block is infeasible (mixed scales): mirror the
            // production fallback by testing everything.
            for (int k = 0; k < N; k++) out.push_back(k);
        }
        // production scans overflow unconditionally; mirror that here
        for (size_t oi = 0; oi < g.overflow.size(); oi++) out.push_back(g.overflow[oi]);
        std::sort(out.begin(), out.end());
        out.erase(std::unique(out.begin(), out.end()), out.end());
        for (int k = 0; k < N; k++) {
            if (dist(p[j], p[k]) <= radius && !std::binary_search(out.begin(), out.end(), k)) {
                missing++;
            }
        }
    }
    return missing;
}

// 2D bounding-box grid for the projected crossing sum. Two projected segments
// can only cross if their axis-aligned bboxes overlap (DESIGN.md lemma D), so
// indexing ring-2 bboxes loses no crossing pair.

struct Grid2D {
    double cell;
    double eps;
    unordered_map<unsigned long long, vector<int> > buckets;
    vector<int> overflow;

    void insertSeg(const point& a, const point& b, int idx) {
        if (!std::isfinite(cell) || cell <= 0) { overflow.push_back(idx); return; }
        double minx = min(a.x, b.x) - eps, maxx = max(a.x, b.x) + eps;
        double miny = min(a.y, b.y) - eps, maxy = max(a.y, b.y) + eps;
        if (!std::isfinite(minx) || !std::isfinite(maxx) ||
            !std::isfinite(miny) || !std::isfinite(maxy)) {
            overflow.push_back(idx);
            return;
        }
        // Check the span and the absolute index in double before casting: a
        // finite segment can still map far outside the int64 range (e.g.
        // coordinate 1e11 with cell 4e-10), and casting is undefined.
        double sx = (maxx - minx) / cell, sy = (maxy - miny) / cell;
        double fx0 = floor(minx / cell), fx1 = floor(maxx / cell);
        double fy0 = floor(miny / cell), fy1 = floor(maxy / cell);
        if (!std::isfinite(sx) || !std::isfinite(sy) || (sx + 1.0) * (sy + 1.0) > 16.0 ||
            fabs(fx0) > 4e18 || fabs(fx1) > 4e18 || fabs(fy0) > 4e18 || fabs(fy1) > 4e18) {
            overflow.push_back(idx);
            return;
        }
        long long x0 = (long long)fx0, x1 = (long long)fx1;
        long long y0 = (long long)fy0, y1 = (long long)fy1;
        for (long long x = x0; x <= x1; x++) {
            for (long long y = y0; y <= y1; y++) {
                buckets[hashCell(x, y)].push_back(idx);
            }
        }
    }

    // false means the query box is too large: the caller should scan everything
    bool querySeg(const point& a, const point& b, vector<int>& out,
                  vector<int>& seen, int stamp) const {
        if (!std::isfinite(cell) || cell <= 0) return false;
        double minx = min(a.x, b.x) - eps, maxx = max(a.x, b.x) + eps;
        double miny = min(a.y, b.y) - eps, maxy = max(a.y, b.y) + eps;
        if (!std::isfinite(minx) || !std::isfinite(maxx) ||
            !std::isfinite(miny) || !std::isfinite(maxy)) return false;
        double sx = (maxx - minx) / cell, sy = (maxy - miny) / cell;
        double fx0 = floor(minx / cell), fx1 = floor(maxx / cell);
        double fy0 = floor(miny / cell), fy1 = floor(maxy / cell);
        if (!std::isfinite(sx) || !std::isfinite(sy) || (sx + 1.0) * (sy + 1.0) > 16.0 ||
            fabs(fx0) > 4e18 || fabs(fx1) > 4e18 || fabs(fy0) > 4e18 || fabs(fy1) > 4e18) {
            return false;
        }
        long long x0 = (long long)fx0, x1 = (long long)fx1;
        long long y0 = (long long)fy0, y1 = (long long)fy1;
        for (long long x = x0; x <= x1; x++) {
            for (long long y = y0; y <= y1; y++) {
                unordered_map<unsigned long long, vector<int> >::const_iterator it =
                    buckets.find(hashCell(x, y));
                if (it != buckets.end()) {
                    for (size_t t = 0; t < it->second.size(); t++) {
                        int idx = it->second[t];
                        if (seen[idx] != stamp) {
                            seen[idx] = stamp;
                            out.push_back(idx);
                        }
                    }
                }
            }
        }
        return true;
    }
};

// ---- shared grid geometry (both simplifiers) -------------------------------

static void ringLengths(const vector<point>& p, int n, vector<double>& out, size_t offset) {
    for (int i = 0; i < n; i++) out[offset + i] = dist(p[i], p[(i + 1) % n]);
}

struct GridGeometry {
    double cell;
    double longLen;
    double lgrid;
};

// Twice the median edge is the overflow threshold; returns false for a
// degenerate polygon.  Segments longer than longLen are scanned
// unconditionally, so the distance bound only has to hold for gridded ones.
static bool gridGeometry(const vector<double>& lens, GridGeometry& g) {
    if (lens.empty()) return false;
    vector<double> sorted(lens);
    size_t mid = sorted.size() / 2;
    std::nth_element(sorted.begin(), sorted.begin() + mid, sorted.end());
    double longLen = 2.0 * sorted[mid];
    if (!(longLen > 0)) return false;
    double lgrid = 0;
    for (size_t i = 0; i < lens.size(); i++) {
        if (lens[i] <= longLen && lens[i] > lgrid) lgrid = lens[i];
    }
    if (!(lgrid > 0)) return false;
    g.longLen = longLen;
    g.lgrid = lgrid;
    g.cell = 2.0 * lgrid;
    return true;
}

// Conservative per-triangle radius (DESIGN.md Lemma A): the triangle is within
// max(incident edges) of its apex, and a gridded segment is at most maxGridLen
// long, so every start point that could intersect is within their sum.
static inline double queryRadius(const point& c, const point& prev, const point& next,
                                 double maxGridLen) {
    double inc = max(dist(c, prev), dist(c, next));
    return (inc + maxGridLen) * (1 + 1e-12) + 1e-15;
}

static int countWithin(const vector<point>& p, int n, const point& c, double radius) {
    int cnt = 0;
    for (int i = 0; i < n; i++) if (dist(c, p[i]) <= radius) cnt++;
    return cnt;
}

long int _getLinkingNumberCpp(int M, double *olddata, int N) {
    double **data = new double*[N];
    long int i,j;
    for(i=0;i<N;i++) {
        data[i] = new double[3];
        data[i][0]=olddata[3*i];
        data[i][1]=olddata[3*i + 1];
        data[i][2]=olddata[3*i + 2];
    }

    long int L = 0;
    int K = N - M;
    bool useGrid = false;
    Grid2D g2;
    vector<int> seen(K > 0 ? K : 1, -1);
    vector<int> cand;
    if (K >= 256 && M > 0)
        {
        vector<double> sides(K);
        double scale = 0;
        for (i = 0; i < N; i++) for (int c = 0; c < 3; c++) scale = max(scale, fabs(data[i][c]));
        for (j = 0; j < K; j++)
            {
            int jj = M + (int)j;
            double *p = data[jj];
            double *q = (jj < N - 1) ? data[jj + 1] : data[M];
            sides[j] = max(fabs(p[0] - q[0]), fabs(p[1] - q[1]));
            }
        vector<double> sorted(sides);
        std::nth_element(sorted.begin(), sorted.begin() + K / 2, sorted.end());
        double cell = 2.0 * sorted[K / 2];
        if (cell > 0)
            {
            g2.cell = cell;
            g2.eps = 1e-12 * (1 + scale);
            for (j = 0; j < K; j++)
                {
                int jj = M + (int)j;
                double *p = data[jj];
                double *q = (jj < N - 1) ? data[jj + 1] : data[M];
                point a, b;
                a.x = p[0]; a.y = p[1]; a.z = p[2];
                b.x = q[0]; b.y = q[1]; b.z = q[2];
                g2.insertSeg(a, b, (int)j);
                }
            if ((int)g2.overflow.size() <= 64) useGrid = true;
            }
        }

    int stamp = 0;
    for(i=0;i<M;i++) {
        double *v1;
        if(i<M-1) v1 = linearCombo(data[i+1],data[i],1,-1);
        else v1 = linearCombo(data[0],data[M-1],1,-1);

        if (useGrid)
            {
            double *b = (i < M - 1) ? data[i + 1] : data[0];
            point pa, pb;
            pa.x = data[i][0]; pa.y = data[i][1]; pa.z = data[i][2];
            pb.x = b[0]; pb.y = b[1]; pb.z = b[2];
            cand.clear();
            stamp++;
            if (g2.querySeg(pa, pb, cand, seen, stamp))
                {
                for (size_t oi = 0; oi < g2.overflow.size(); oi++)
                    {
                    int idx = g2.overflow[oi];
                    if (seen[idx] != stamp) { seen[idx] = stamp; cand.push_back(idx); }
                    }
                for (size_t ci = 0; ci < cand.size(); ci++)
                    {
                    int jj = M + cand[ci];
                    double *v2;
                    if(jj<N-1) v2 = linearCombo(data[jj+1],data[jj],1,-1);
                    else v2 = linearCombo(data[M],data[N-1],1,-1);
                    L += intersectValue(data[i],v1,data[jj],v2);
                    delete[] v2;
                    }
                }
            else
                {
                for(j=M;j<N;j++) {
                    double *v2;
                    if(j<N-1) v2 = linearCombo(data[j+1],data[j],1,-1);
                    else v2 = linearCombo(data[M],data[N-1],1,-1);
                    L+=intersectValue(data[i],v1,data[j],v2);
                    delete[] v2;
                }
                }
            }
        else
            {
            for(j=M;j<N;j++) {
                double *v2;
                if(j<N-1) v2 = linearCombo(data[j+1],data[j],1,-1);
                else v2 = linearCombo(data[M],data[N-1],1,-1);
                L+=intersectValue(data[i],v1,data[j],v2);
                delete[] v2;
            }
            }
        delete[] v1;
    }

    for(i=0;i<N;i++) delete[] data[i];
    delete[] data;

    // L is the signed crossing sum of the two curves in the z-projection. Each
    // crossing is counted once, with sign (over x under).z, which is the standard
    // crossing sign: L = 2 * lk in the Gauss convention
    // lk = 1/(4 pi) oint oint (x - y).(dx x dy)/|x - y|^3.
    return L/2;
}


void _mutualSimplifyCpp (
    double *datax1, double *datay1, double *dataz1, int N1,
    double *datax2, double *datay2, double *dataz2, int N2,
    long *ret, int forceGrid
    )
 {
    int M = 0;
    int sum = 0;
    int t=0,s=0,k=0, k1;
    int turn=0;
    bool breakflag;

    vector <point> position1;
    vector <point> newposition1;
    vector <int> todelete1;

    vector <point> position2;
    vector <point> newposition2;
    vector <int> todelete2;

    int i;

    ret[0] = N1;
    ret[1] = N2;
    // Returns before the jitter loops: a triangle consumes no rand() draws.
    if (N1 <= 3) return;  // a triangle is the minimal closed polygon

    position1=vector<point>(N1);
    newposition1=vector<point>(N1);

    position2=vector<point>(N2);
    newposition2=vector<point>(N2);

    for (i=0;i<N1;i++)
    {
    position1[i].x = datax1[i] +  0.000000000000001*(rand()%1000);
    position1[i].y = datay1[i] +  0.00000000000000001*(rand()%1000);
    position1[i].z = dataz1[i] +  0.00000000000000001*(rand()%1000);
    }

    for (i=0;i<N2;i++)
    {
    position2[i].x = datax2[i]  +  0.000000000000001*(rand()%1000);
    position2[i].y = datay2[i]  +  0.0000000000000000001*(rand()%1000);
    position2[i].z  = dataz2[i] +  0.0000000000000000001*(rand()%1000);
    }

    todelete1 = vector <int> (N1);
    todelete2 = vector <int> (N2);

    for (i=0;i<N1;i++) todelete1[i] == -2;
    for (i=0;i<N2;i++) todelete2[i] == -2;

    // Conservative candidate grids over both rings (see _simplifyCpp).
    bool useGrid = false;
    Grid3D grid1, grid2;
    vector<int> cand1, cand2;
    if ((forceGrid != 0 || N1 >= 1000) && N2 > 0)
        {
        int total = N1 + N2;
        vector<double> lens(total);
        ringLengths(position1, N1, lens, 0);
        ringLengths(position2, N2, lens, N1);
        GridGeometry gg;
        if (gridGeometry(lens, gg))
            {
            int samples = min(4, N1);
            long long totalCand = 0;
            for (int si = 0; si < samples; si++)
                {
                int sj = 1 + (int)((long long)si * (N1 - 2) / samples);
                double R = queryRadius(position1[sj], position1[sj-1], position1[sj+1], gg.lgrid);
                totalCand += countWithin(position1, N1, position1[sj], R);
                totalCand += countWithin(position2, N2, position1[sj], R);
                }
            if (forceGrid != 0 || totalCand >= 8LL * samples)
                {
                grid1.build(N1, position1, gg.cell, gg.longLen);
                grid2.build(N2, position2, gg.cell, gg.longLen);
                if ((int)(grid1.overflow.size() + grid2.overflow.size()) <= 64) useGrid = true;
                }
            }
        }

    for (int ttt = 0; ttt < 1; ttt++)
        {
        turn++;
        M=0;
        for (i=0;i<N1;i++) todelete1[i] = -2;
        for (i=0;i<N2;i++) todelete2[i] = -2;

        for (int j=1;j<N1-1;j++)  //going over all elements trying to delete
            {

            breakflag = false; //by default we delete thing
            bool scanned = false;

            if (useGrid)
                {
                double Rtol = queryRadius(position1[j], position1[j-1], position1[j+1],
                                          max(grid1.maxGridLen, grid2.maxGridLen));
                cand1.clear();
                cand2.clear();
                if (grid1.query(position1[j], Rtol, cand1) && grid2.query(position1[j], Rtol, cand2))
                    {
                    std::sort(cand1.begin(), cand1.end());
                    cand1.erase(std::unique(cand1.begin(), cand1.end()), cand1.end());
                    std::sort(cand2.begin(), cand2.end());
                    cand2.erase(std::unique(cand2.begin(), cand2.end()), cand2.end());
                    for (size_t ci = 0; ci < cand1.size(); ci++)
                        {
                        k = cand1[ci];
                        if (k < j-2 || k > j+1)
                            {
                            if (dist(position1[j], position1[k]) <= Rtol)
                                {
                                if (k < N1 - 1) k1 = k + 1;
                                else k1 = 0;
                                sum = intersect(position1[j-1],position1[j],position1[j+1],position1[k],position1[k1]);
                                if (sum != 0) { breakflag = true; break; }
                                }
                            }
                        }
                    if (!breakflag)
                        for (size_t oi = 0; oi < grid1.overflow.size(); oi++)
                            {
                            k = grid1.overflow[oi];
                            if (k < j-2 || k > j+1)
                                {
                                if (k < N1 - 1) k1 = k + 1;
                                else k1 = 0;
                                sum = intersect(position1[j-1],position1[j],position1[j+1],position1[k],position1[k1]);
                                if (sum != 0) { breakflag = true; break; }
                                }
                            }
                    if (!breakflag)
                        {
                        for (size_t ci = 0; ci < cand2.size(); ci++)
                            {
                            k = cand2[ci];
                            if (dist(position1[j], position2[k]) <= Rtol)
                                {
                                if (k < N2 - 1) k1 = k + 1;
                                else k1 = 0;
                                sum = intersect(position1[j-1],position1[j],position1[j+1],position2[k],position2[k1]);
                                if (sum != 0) { breakflag = true; break; }
                                }
                            }
                        }
                    if (!breakflag)
                        for (size_t oi = 0; oi < grid2.overflow.size(); oi++)
                            {
                            k = grid2.overflow[oi];
                            if (k < N2 - 1) k1 = k + 1;
                            else k1 = 0;
                            sum = intersect(position1[j-1],position1[j],position1[j+1],position2[k],position2[k1]);
                            if (sum != 0) { breakflag = true; break; }
                            }
                    scanned = true;
                    }
                }

            if (!scanned)
                {
                for (k=0;k<N1;k++)  //going over all triangles to check
                    {
                    if (k < j-2 || k > j+1)
                        {
                        if (k < N1 - 1) k1 = k + 1;
                        else k1 = 0;
                        sum = intersect(position1[j-1],position1[j],position1[
                            j+1],position1[k],position1[k1]);
                        if (sum!=0)
                            {
                            //printf("intersection at %d,%d\n",j,k);
                            breakflag = true; //keeping thing
                            break;
                            }
                        }
                    }

                if (breakflag == false)
                {
                for (k=0;k<N2;k++)  //going over all triangles to check
                    {
                        if (k < N2 - 1) k1 = k + 1;
                        else k1 = 0;
                        sum = intersect(position1[j-1],position1[j],position1[
                            j+1],position2[k],position2[k1]);
                        if (sum!=0)
                            {
                            //printf("crossintersection at %d,%d\n",j,k);
                            breakflag = true; //keeping thing
                            break;
                            }
                    }
                 }
                }

            if (breakflag ==false)
            {
            todelete1[M++] = j;
            position1[j] = (position1[j-1] + position1[j+1])* 0.5;
            if (useGrid)
                {
                double lenPrev = dist(position1[j-1], position1[j]);
                if (lenPrev > grid1.longLen) grid1.move(j-1, position1[j-1], lenPrev);
                else grid1.noteLength(lenPrev);
                grid1.move(j, position1[j], dist(position1[j], position1[j+1]));
                }
            //printf("%d will be deleted at %d\n",j,k);
            j++;
            //break;
            }
            }
        t = 0;//pointer for todelete
        s = 0;//pointer for newposition
        if (M==0)
            {
            break;
            }
        for (int j=0;j<N1;j++)
            {
            if (todelete1[t] == j)
                {
                t++;
                continue;
                }
            else
                {
                newposition1[s++] = position1[j];
                }
            }
        N1 = s;
        M = 0;
        t = 0;
        position1 = newposition1;
        }

    ret[0] = N1;
    ret[1] = N2;

    for (i=0;i<N1;i++)
    {
    datax1[i]  = position1[i].x;
    datay1[i]  = position1[i].y;
    dataz1[i]  = position1[i].z;
    }
    for (i=0;i<N2;i++)
    {
    datax2[i]  = position2[i].x;
    datay2[i]  = position2[i].y;
    dataz2[i]  = position2[i].z;
    }
}


int _simplifyCpp (double *datax, double *datay, double *dataz, int N, int forceGrid)
{
    int M = 0;
    int k1;
    int sum = 0;
    int t=0,s=0,k=0;
    int turn=0;
    bool breakflag;
    double maxdist;

    vector <point> position;
    vector <point> newposition;
    vector <int> todelete;
    int i;

    position=vector<point>(N);
    newposition=vector<point>(N);

    for (i=0;i<N;i++)
    {
        position[i].x = datax[i] + 0.000000000001*(rand()%1000);
        position[i].y = datay[i] + 0.00000000000001*(rand()%1000);
        position[i].z = dataz[i] + 0.0000000000001*(rand()%1000);
    }

    todelete = vector <int> (N);
    for (i=0;i<N;i++) todelete[i] == -2;
    bool gridRejected = false;  // a sparse ring stays sparse as it simplifies
    for (int xxx = 0; xxx < 1000; xxx++)
        {
        if (N <= 3) break;  // a triangle is the minimal closed polygon
        maxdist = 0;
        for (i=0;i<N;i++)
        {
        if (dist(position[i],position[(i+1)%N]) > maxdist) {maxdist = dist(position[i],position[(i+1)%N]);}
        }
        // --- conservative candidate grid: O(N) expected per sweep ---
        bool useGrid = false;
        Grid3D grid;
        vector<int> cand;
        if (((forceGrid != 0) || (!gridRejected && N >= 2048)) && maxdist > 0)
            {
            vector<double> lens(N);
            ringLengths(position, N, lens, 0);
            GridGeometry gg;
            if (gridGeometry(lens, gg))
                {
                // The distance skip is already near-linear on smooth, sparse
                // rings (e.g. a tight torus knot); the grid pays off when a
                // vertex has many local neighbours (melt/lattice density).
                // Sample 4 vertices: fewer than ~8 candidates means the
                // linear skip is the better path.
                int samples = min(4, N);
                long long totalCand = 0;
                for (int si = 0; si < samples; si++)
                    {
                    int sj = 1 + (int)((long long)si * (N - 2) / samples);
                    totalCand += countWithin(position, N, position[sj],
                                             queryRadius(position[sj], position[sj-1], position[sj+1], gg.lgrid));
                    }
                if (forceGrid != 0 || totalCand >= 8LL * samples)
                    {
                    grid.build(N, position, gg.cell, gg.longLen);
                    if ((int)grid.overflow.size() <= 64) useGrid = true;
                    }
                }
            if (!useGrid) gridRejected = true;
            }
        turn++;
        M=0;
        for (i=0;i<N;i++) todelete[i] = -2;
        for (int j=1;j<N-1;j++)  //going over all elements trying to delete
            {
            breakflag = false; //by default we delete thing
            bool scanned = false;

            if (useGrid)
                {
                double Rtol = queryRadius(position[j], position[j-1], position[j+1], grid.maxGridLen);
                cand.clear();
                if (grid.query(position[j], Rtol, cand))
                    {
                    std::sort(cand.begin(), cand.end());
                    cand.erase(std::unique(cand.begin(), cand.end()), cand.end());
                    for (size_t ci = 0; ci < cand.size(); ci++)
                        {
                        k = cand[ci];
                        if (k < j-2 || k > j+1)
                            {
                            if (dist(position[j],position[k]) <= Rtol)
                                {
                                if (k < N-1) k1 = k+1;
                                else k1 = 0;
                                sum = intersect(
                                    position[j-1],position[j],position[j+1],
                                    position[k],position[k1]);
                                if (sum!=0) { breakflag = true; break; }
                                }
                            }
                        }
                    // Overflow segments are longer than the grid's length bound:
                    // test them unconditionally (the bound does not apply).
                    if (!breakflag)
                        for (size_t oi = 0; oi < grid.overflow.size(); oi++)
                            {
                            k = grid.overflow[oi];
                            if (k < j-2 || k > j+1)
                                {
                                if (k < N-1) k1 = k+1;
                                else k1 = 0;
                                sum = intersect(
                                    position[j-1],position[j],position[j+1],
                                    position[k],position[k1]);
                                if (sum!=0) { breakflag = true; break; }
                                }
                            }
                    scanned = true;
                    }
                }

            if (!scanned)
            for (k=0;k<N;k++)  //going over all triangles to check
                {
                long double dd = dist(position[j],position[k]);
                if (dd  <=  2 * maxdist * (1 + 1e-12) + 1e-15)
                {

                if (k < j-2 || k > j+1)
                    {
                    if (k < N-1) k1 = k+1;
                    else k1 = 0;
                    sum = intersect(
                        position[j-1],position[j],position[j+1],
                        position[k],position[k1]);
                    if (sum!=0)
                        {
                        //printf("intersection at %d,%d\n",j,k);
                        breakflag = true; //keeping thing
                        break;
                        }
                    }
		        }
		else
		{
			if (maxdist > 0) k += max(((int)(dd / maxdist) - 3), 0);
		}
                }
            if (breakflag ==false)
            {
            todelete[M++] = j;
            position[j] = (position[j-1] + position[j+1])* 0.5;
            if (useGrid)
                {
                double lenPrev = dist(position[j-1], position[j]);
                if (lenPrev > grid.longLen) grid.move(j-1, position[j-1], lenPrev);
                else grid.noteLength(lenPrev);
                grid.move(j, position[j], dist(position[j], position[j+1]));
                }
            //printf("%d will be deleted at %d\n",j,k);
            j++;
            //break;
            }
            }
        t = 0;//pointer for todelete
        s = 0;//pointer for newposition
        if (M==0)
            {
            break;
            }
        for (int j=0;j<N;j++)
            {
            if (todelete[t] == j)
                {
                t++;
                continue;
                }
            else
                {
                newposition[s++] = position[j];
                }
            }
        N = s;  // shrink the working chain: later sweeps must not read the
                // stale tail of the buffer (it holds garbage points, and the
                // wrap-around N-1 -> 0 closure edge would be lost otherwise);
                // _mutualSimplifyCpp already does this via N1 = s
        M = 0;
        t = 0;
        position = newposition;
    }

    for (i=0;i<N;i++)
    {
        datax[i]  = position[i].x;
        datay[i]  = position[i].y;
        dataz[i]  = position[i].z;
    }
    return N;  // N, not s: s is 0 if the first sweep deleted nothing
}