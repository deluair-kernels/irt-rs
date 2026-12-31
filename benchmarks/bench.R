x <- as.matrix(read.csv("target/indicators.csv", colClasses="integer"))
grid <- read.table("target/grid.txt")
tq <- grid[[1]]
k <- ncol(x)
fit <- function() {
    raw <- rowSums(x)
    hist <- tabulate(raw+1, k+1)
    totals <- colSums(x)
    b <- numeric(k)
    change <- Inf
    for (iter in 0:500) {
        base <- grid[[2]] - rowSums(log1p(exp(outer(tq,b,"-"))))
        post <- exp(outer(0:k,tq) + rep(base,each=k+1))
        post <- post / rowSums(post)
        counts <- drop(hist %*% post)
        if (change <= 1e-12) break
        old <- b
        for (j in 1:50) {
            p <- plogis(outer(tq,b,"-"))
            step <- drop((counts %*% p - totals) / (counts %*% (p*(1-p))))
            b <- b + pmin(2,pmax(-2,step))
            if (max(abs(step)) < 1e-13) break
        }
        change <- max(abs(old-b))
    }
    stopifnot(change <= 1e-12)
    p <- plogis(outer(tq,b,"-"))
    m <- post %*% p
    info <- diag(drop(counts %*% (p*(1-p)))) - crossprod(p,counts*p) + crossprod(m,hist*m)
    cov <- solve(info)
    eap <- drop(post %*% tq)
    scores <- eap[raw+1]
    list(scores=scores, b=b, cov=cov, eap=eap)
}
fit <- compiler::cmpfun(fit)
start <- proc.time()[["elapsed"]]
r <- fit()
elapsed <- proc.time()[["elapsed"]] - start
stopifnot(all(r$scores == r$eap[rowSums(x)+1]))
cat(sprintf("%.17g",c(elapsed,r$b,sqrt(diag(r$cov)),r$eap)),sep="\n")
