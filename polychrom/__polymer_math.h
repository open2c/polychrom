#ifndef POLYMER_MATH_H
#define POLYMER_MATH_H
long int _getLinkingNumberCpp(int M, double *olddata, int N);

void _mutualSimplifyCpp ( 
    double *datax1, double *datay1, double *dataz1, int N1,
    double *datax2, double *datay2, double *dataz2, int N2,
    long *ret, int forceGrid
    );
    
int _simplifyCpp (double *datax, double *datay, double *dataz, int N, int forceGrid);

int _gridSelftestCpp (double *datax, double *datay, double *dataz, int N,
                      double cell, double radius, int moves, int seed, double longLen);

#endif
