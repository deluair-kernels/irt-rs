#define _POSIX_C_SOURCE 200809L
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static double seconds(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec + t.tv_nsec * 1e-9;
}

static double read_number(void) {
    double x;
    if (scanf("%lf", &x) != 1) exit(2);
    return x;
}

static double estimate(int k, int q, const unsigned char *row,
                       const double *p, const double *theta,
                       int patterns) {
    int index = 0;
    for (int i = 0; i < k; ++i) index = 2*index+row[i];
    if (index >= patterns) exit(2);
    const double *prob = p+index*q;
    double s[4] = {0}, m[4] = {0};
    int j = 0;
    for (; j+3 < q; j += 4) {
        for (int h = 0; h < 4; ++h) {
            double v = prob[j+h];
            s[h] += v;
            m[h] += v * theta[j+h];
        }
    }
    double den = s[0]+s[1]+s[2]+s[3], num = m[0]+m[1]+m[2]+m[3];
    for (; j < q; ++j) {
        den += prob[j];
        num += prob[j]*theta[j];
    }
    return num/den;
}

int main(void) {
    int n = read_number(), k = read_number(), q = read_number(), reps = read_number();
    if (n != 1000 || k != 5 || q < 2 || q > 100) return 2;
    double b[k], theta[q], w[q], table[32*q], p[2*k*q];
    unsigned char x[n*k];
    for (int i = 0; i < k; ++i) b[i] = read_number();
    for (int i = 0; i < n*k; ++i) {
        double v = read_number();
        if (v != 0 && v != 1) return 2;
        x[i] = v;
    }
    for (int j = 0; j < q; ++j) {
        theta[j] = read_number();
        w[j] = read_number();
        for (int i = 0; i < k; ++i) {
            double z = theta[j] - b[i];
            p[(2*i)*q+j] = 1/(1+exp(z));
            p[(2*i+1)*q+j] = 1/(1+exp(-z));
        }
    }
    for (int r = 0; r < 32; ++r)
        for (int j = 0; j < q; ++j) {
            double prob = w[j];
            for (int i = k-1; i >= 0; --i)
                prob *= p[(2*i + ((r >> (k-1-i)) & 1))*q+j];
            table[r*q+j] = prob;
        }
    double out[n];
    for (int run = 0; run < 10; ++run) {
        double start = seconds();
        for (int r = 0; r < reps; ++r) {
            for (int i = 0; i < n; ++i)
                out[i] = estimate(k, q, x+i*k, table, theta, 32);
            __asm__ volatile("" : : "r"(out) : "memory");
        }
        double elapsed = seconds()-start, sum = 0;
        long long fixed = 0;
        for (int i = 0; i < n; ++i) {
            sum += out[i]*out[i];
            fixed += llround(out[i]*out[i]*1e9);
        }
        printf("%.12g %.17g %lld\n", elapsed, sum, fixed);
    }
}
