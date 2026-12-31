version 19.5
set more off
import delimited using target/indicators.csv, clear
timer on 1
quietly irt 1pl _all, cns(a@1) intmethod(ghermite) intpoints(48) tolerance(1e-12) ltolerance(1e-14) nrtolerance(1e-12)
predict double score, latent
timer off 1
assert e(converged)
timer list 1
scalar elapsed = r(t1)
matrix b = e(b)
matrix V = e(V)
egen total = rowtotal(highbp-diabetes_binary)
sort total
by total: assert abs(score-score[1])<1e-10
by total: keep if _n==1
assert _N==7
file open f using target/stata.txt, write replace
file write f %24.17g (elapsed) _n
forvalues j=2(2)12 {
    file write f %24.17g (-b[1,`j']) _n
}
forvalues j=2(2)12 {
    file write f %24.17g (sqrt(V[`j',`j'])) _n
}
forvalues j=1/7 {
    file write f %24.17g (score[`j']) _n
}
file close f
