/* Numerical reductions for the demonstration renderer; no solver state. */
#include <stddef.h>
#include <math.h>
int demo_fields(size_t n,const double *base,const double *full,const double *radiation,
                double *background_intensity,double *radiation_intensity,
                double *intensity_change,double *superposition_max_error) {
    *superposition_max_error=0.;
    for(size_t i=0;i<n;i++) {
        double b2=0.,d2=0.,cross=0.;
        for(size_t d=0;d<3;d++) {
            size_t k=3*i+d;
            if(!isfinite(base[k])||!isfinite(full[k])||!isfinite(radiation[k]))return 1;
            double delta=full[k]-base[k];
            b2+=base[k]*base[k];d2+=delta*delta;cross+=2.*base[k]*delta+delta*delta;
            double error=fabs(delta-radiation[k]);
            if(error>*superposition_max_error)*superposition_max_error=error;
        }
        background_intensity[i]=b2;radiation_intensity[i]=d2;intensity_change[i]=cross;
        if(!isfinite(b2)||!isfinite(d2)||!isfinite(cross))return 1;
    }
    return 0;
}
int demo_density(size_t n,const double *old_charge,const double *new_charge,double *delta_n) {
    for(size_t i=0;i<n;i++) {
        if(!isfinite(old_charge[i])||!isfinite(new_charge[i]))return 1;
        delta_n[i]=old_charge[i]-new_charge[i];
    }
    return 0;
}
