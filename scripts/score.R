# One checkpoint per dataset. Run from the repository root.
suppressPackageStartupMessages({library(dplyr);library(tidyr)})
options(warn=2)
data.table::setDTthreads(1L)
labels <- list(car=c("Log baseline rate","Habitat effect","Spatial precision","Neighbor dependence"),
               neighbor=c("Growth at mean crowding (mm)","Initial size effect (mm)",
                          "Crowding effect (mm)","Biomass power","Distance decay","Residual SD (mm)"))
truth <- list(car=c(.10,.28,1.75,.70),neighbor=c(15.4,.7,-.85,.8,1.2,2))
score <- function(model,i) {
  prefix <- file.path("build","sim",model,i)
  output <- paste0(prefix,".rds")
  if(file.exists(output)) return(invisible(NULL))
  times <- jsonlite::read_json(paste0(prefix,".done"),simplifyVector=TRUE)
  methods <- unique(times[,2])
  stopifnot(all(times[,1]==model),all(times[,5]=="1000"),all(times[,6]=="1500"),
            all(times[,7]=="0.9"),all(table(times[,2],times[,3])==1),
            all(times[times[,2]=="dense",9]==times[times[,2]=="sparse",9]),
            all(tapply(times[,4],times[,3],function(x) length(unique(x)))==1))
  rows <- data.table::fread(paste0(prefix,".csv"),header=FALSE,data.table=FALSE)
  stopifnot(nrow(rows)==6000*(length(methods)-1),all(is.finite(as.matrix(rows[,-1]))))
  results <- lapply(setdiff(methods,"dense"),function(method){
    d <- rows[rows[[1]]==method,-1]
    stopifnot(all(d[,1]==rep(1:4,each=1500)),all(d[,4]>0),all(d[,6]>0))
    q <- as.matrix(d[,-(1:8)])
    effects <- if(model=="car") cbind(.06*q[,1],.035*q[,2],exp(.12*q[,3]),plogis(q[,4])) else
      cbind(15+q[,1]/10,q[,2:3]/10,exp(q[,4:5]/10),2*exp(q[,6]/20))
    bfmi <- min(tapply(d[,8],d[,1],function(e)mean(diff(e)^2)/var(e)))
    div <- sum(d[,7])
    depth <- sum(d[,5]>=10)
    metrics <- t(apply(effects,2,function(x) {
      mat <- matrix(x,ncol=4)
      c(estimate=mean(x),lower=unname(quantile(x,.025)),upper=unname(quantile(x,.975)),
        rhat=posterior::rhat(mat),bulk=posterior::ess_bulk(mat),tail=posterior::ess_tail(mat))
    }))
    ok <- isTRUE(div==0 && depth==0 && bfmi>.3 && max(metrics[,"rhat"])<1.01 &&
                   min(metrics[,"bulk"])>=400 && min(metrics[,"tail"])>=400)
    data.frame(model,id=i,method,parameter=labels[[model]],truth=truth[[model]],metrics,
               bfmi,div,depth,ok,row.names=NULL)
  })
  out <- bind_rows(results)
  out <- bind_rows(out,mutate(filter(out,method=="sparse"),method="dense"))
  out$seconds <- as.numeric(tapply(as.numeric(times[,8]),times[,2],sum)[out$method])
  stopifnot(all(is.finite(out$estimate)),all(out$seconds>0))
  saveRDS(out,paste0(output,".tmp"))
  stopifnot(file.rename(paste0(output,".tmp"),output))
}
args <- commandArgs(TRUE)
n <- if(length(args)) as.integer(args[1]) else 1000L
for(i in seq_len(n)) for(m in names(labels)){
  path <- file.path("build","sim",m,paste0(i,".done"))
  while(!file.exists(path)) {
    if(!"watch" %in% args) stop("missing ",path)
    Sys.sleep(4)
  }
  score(m,i)
  if(i%%50==0) cat(m,i,"\n")
}
if(n!=1000) quit()
full <- bind_rows(lapply(names(labels),function(m)
  bind_rows(lapply(seq_len(n), function(i) readRDS(file.path("build","sim",m,paste0(i,".rds"))))))) |>
  group_by(model,id) |> mutate(common=all(ok)) |> ungroup() |>
  mutate(error=estimate-truth,covered=lower<=truth & upper>=truth)
fit <- full |> group_by(model,id,method) |>
  summarise(seconds=first(seconds),ok=first(ok),common=first(common),bfmi=first(bfmi),
            div=first(div),depth=first(depth),rhat=max(rhat),bulk=min(bulk),tail=min(tail),.groups="drop")
stopifnot(all(table(fit$model,fit$method)==1000),all(table(fit$model,fit$id,fit$method)==1))
perf <- fit |> group_by(model,method) |>
  summarise(n=n(),passed=sum(ok),common=sum(common),median_s=median(seconds),
            mean_s=mean(seconds),total_s=sum(seconds),p10=quantile(seconds,.1),p90=quantile(seconds,.9),
            divergences=sum(div>0),depth=sum(depth>0),energy=sum(bfmi<=.3),
            high_rhat=sum(rhat>=1.01),low_ess=sum(bulk<400|tail<400),.groups="drop")
acc <- bind_rows(mutate(full,sample="All"),mutate(filter(full,common),sample="Common")) |>
  group_by(model,method,sample,parameter,truth) |>
  summarise(n=n(),bias=mean(error),bias_se=sd(error)/sqrt(n()),rmse=sqrt(mean(error^2)),
            coverage=mean(covered)*100,width=mean(upper-lower),.groups="drop")
print(perf,width=Inf)
write.csv(perf,"results/sim-performance.csv",row.names=FALSE)
write.csv(acc,"results/sim-accuracy.csv",row.names=FALSE)
write.csv(fit,"results/sim-fits.csv",row.names=FALSE)
dest <- gzfile("results/sim-estimates.csv.gz","wt")
write.csv(select(full,model,id,method,parameter,truth,estimate,lower,upper,covered),
          dest,row.names=FALSE)
close(dest)
