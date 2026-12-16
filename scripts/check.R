# Match every component of the negative log density and its derivatives.
# The mode is a separate numerical diagnostic. We start HMC from dispersed
# perturbations of the supplied reference, independent of this optimization.
library(jsonlite)
dir.create("build",showWarnings=FALSE)
dir.create("results",showWarnings=FALSE)
run <- function(bin, args, output) {
  status <- system2(bin, args, stdout = output)
  if (status != 0) stop("Failed ", bin, " ", paste(args, collapse=" "), ". See ", output)
}
check_model <- function(model) {
  base <- file.path("build", model)
  ref <- read.csv(paste0("data/",model,"-parameters.csv"))$initial
  k <- length(ref)
  set.seed(if (model=="car") 2451 else 8932)
  starts <- t(replicate(4, ref + rnorm(k, sd=.65)))
  for (id in 1:4)
    write_json(list(q=starts[id,]),paste0(base,"-init-",id,".json"),digits=NA)
  cmdstan <- function(args, tag) {
    file <- paste0(base,tag,".csv")
    run(base, c(args, "data", paste0("file=data/",model,".json"), "random", "seed=24897",
                "output",paste0("file=",file),"sig_figs=17"), paste0(base, tag, ".log"))
    m <- as.matrix(read.csv(file,comment.char="#"))
    stopifnot(all(is.finite(m)),ncol(m)==k+1)
    m
  }
  opt <- cmdstan(c("optimize","algorithm=lbfgs","tol_grad=1e-4","tol_rel_obj=10000",
                   "tol_rel_grad=1","iter=3000",paste0("init=",base,"-init-1.json")),"-mode")
  stopifnot(nrow(opt)==1,any(grepl("Optimization terminated normally",readLines(paste0(base,"-mode.log")))))
  mode <- opt[1,-1]
  rust <- function(points, layout="sparse") {
    file <- paste0(base,"-check.json")
    write_json(list(params_r=points),file,digits=NA)
    output <- paste0(base,"-eval.csv")
    run("target/release/rustan", c("eval",model,layout,file),output)
    values <- as.matrix(read.csv(output,header=FALSE))
    stopifnot(all(is.finite(values)),ncol(values)==k+1,nrow(values)==nrow(points))
    values
  }
  for (j in 1:4) {
    h <- 1e-4
    v <- rust(sweep(rbind(numeric(k),diag(k)*h,-diag(k)*h),2,mode,"+"))
    H <- (v[1+seq_len(k),-1]-v[1+k+seq_len(k),-1])/(2*h)
    stopifnot(max(abs(H-t(H)))<1e-5)
    H <- (H+t(H))/2
    mineig <- min(eigen(H,symmetric=TRUE,only.values=TRUE)$values)
    grad <- max(abs(v[1,-1]))
    if (grad<1e-7 || j==4) break
    mode <- mode - solve(H, v[1,-1])
  }
  stopifnot(grad<1e-4, mineig>0, all(diag(chol(H))>0))
  points <- rbind(starts,ref,mode)
  sparse <- rust(points)
  dense <- rust(points,"dense")
  # A separate vector per call avoids any row/column convention in Stan JSON.
  stan <- do.call(rbind, lapply(seq_len(nrow(points)), function(i) {
    path <- paste0(base,"-point.json")
    write_json(list(q=points[i,]), path, digits=NA)
    -cmdstan(c("log_prob",paste0("constrained_params=",path)),paste0("-log-prob-",i))
  }))
  stopifnot(nrow(stan)==nrow(points))
  error <- abs(sparse-stan)
  result <- data.frame(model,k,points=nrow(stan),max_grad=grad,min_eigen=mineig,
      max_dense_error=max(abs(sparse-dense)),max_stan_nll=max(error[,1]),
      max_stan_grad=max(error[,-1]))
  print(result)
  stopifnot(max(error)<1e-7,max(abs(sparse-dense))<1e-8)
  result
}
checks <- do.call(rbind,lapply(c("car","neighbor"),check_model))
write.csv(checks,"results/checks.csv",row.names=FALSE)
