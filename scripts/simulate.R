# Conditional on the two published designs, simulate independent responses.
library(jsonlite)
car <- read_json("data/car.json",simplifyVector=TRUE)
sc <- read_json("data/neighbor.json",simplifyVector=TRUE)
W <- matrix(0,car$n,car$n)
W[cbind(car$node1,car$node2)] <- 1
U <- chol(1.75*(diag(car$degree)-.7*(W+t(W))))
pressure <- diff(c(0,cumsum(exp(.8*sc$log_b[sc$col_idx]-1.2*sc$z)))[sc$start])
mu <- 15.4+.7*sc$x-.85*(pressure-mean(pressure))
for (model in c("car","neighbor")) {
  dir.create(file.path("build","sim",model),recursive=TRUE,showWarnings=FALSE)
  for(i in seq_len(1000)) {
    prefix <- file.path("build","sim",model,i)
    set.seed(100000+i+10000*(model=="neighbor"))
    if(model=="car") {
      eta <- .10+.28*car$habitat+backsolve(U,rnorm(car$n))
      y <- rpois(car$n,car$effort*exp(eta))
      ref <- c(rep(0,4),log((y+2)/(car$effort+2))*sqrt(y+6))
      outcome <- list(y=y,eta=eta)
    } else {
      outcome <- list(growth=rnorm(sc$N,mu,2))
      ref <- c(0,0,-5,0,0,0)
    }
    outcome$starts <- t(replicate(4,ref+rnorm(length(ref),sd=.65)))
    write_json(outcome,paste0(prefix,".json"),digits=NA)
  }
}
