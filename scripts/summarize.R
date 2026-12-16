# Recompute summaries on natural units from retained, unthinned draws.
suppressPackageStartupMessages({
  library(dplyr)
  library(purrr)
  library(tidyr)
})
options(warn=2)
runs <- read.csv("results/runs.csv")
inputs <- jsonlite::read_json("data/car.json", simplifyVector=TRUE)
labels <- list(
  car=c("Log baseline rate", "Habitat effect", "Spatial precision", "Neighbor dependence"),
  neighbor=c("Growth at mean crowding (mm)", "Initial size effect (mm)",
             "Crowding effect (mm)", "Biomass power", "Distance decay", "Residual SD (mm)")
)
truth <- list(car=c(.10,.28,1.75,.70), neighbor=c(15.4,.7,-.85,.8,1.2,2))

natural <- function(q, model) {
  if (model=="car") {
    rates <- sweep(q[,-(1:4)],2,sqrt(inputs$y+6),"/")
    out <- cbind(.06*q[,1],.035*q[,2],exp(.12*q[,3]),plogis(q[,4]),rates)
    colnames(out) <- c(labels$car, sprintf("Log rate %03d",seq_len(ncol(rates))))
  } else {
    out <- cbind(15+q[,1]/10,q[,2:3]/10,exp(q[,4:5]/10),2*exp(q[,6]/20))
    colnames(out) <- labels$neighbor
  }
  out
}

per_parameter <- function(x) {
  bounds <- unname(quantile(x,c(.025,.975)))
  tibble(mean=mean(x),sd=sd(c(x)),lower=bounds[1],upper=bounds[2],
         rhat=posterior::rhat(x),bulk=posterior::ess_bulk(x),
         tail=posterior::ess_tail(x),mcse=posterior::mcse_mean(x))
}

collect <- function(model,method) {
  cat(model,method,"\n")
  info <- filter(runs,.data$model==.env$model,.data$method==.env$method) |> arrange(chain)
  k <- nrow(read.csv(paste0("data/",model,"-parameters.csv")))
  stopifnot(identical(info$chain,1:4))
  chains <- map(info$chain,function(id){
    file <- sprintf("build/%s-%s-%d.csv",model,method,id)
    d <- read.csv(file,comment.char="#")
    stopifnot(nrow(d)==info$draws[id],all(is.finite(as.matrix(d))),
              all(d$accept_stat__>=0 & d$accept_stat__<=1+1e-12),
              all(d$n_leapfrog__>0),all(d$stepsize__>0),
              identical(names(d)[-(1:7)],paste0("q.",seq_len(k))))
    list(q=natural(as.matrix(d[,-(1:7)]),model),
         diagnostics=tibble(model,method,chain=id,seconds=info$seconds[id],
                divergences=sum(d$divergent__),depth_hits=sum(d$treedepth__>=10),
                bfmi=mean(diff(d$energy__)^2)/var(d$energy__),steps=mean(d$n_leapfrog__),
                accept=mean(d$accept_stat__), step_size=mean(d$stepsize__)))
  })
  stats <- map_dfr(seq_len(k),function(i){
    x <- do.call(cbind,map(chains, ~ .x$q[,i]))
    per_parameter(x) |> mutate(model,method,parameter=colnames(chains[[1]]$q)[i],
                    truth=truth[[model]][i],.before=1)
  })
  list(stats=stats,chains=map_dfr(chains,"diagnostics"))
}

all_runs <- runs |> distinct(model,method) |> pmap(collect)
chains <- map_dfr(all_runs,"chains")
stats <- map_dfr(all_runs,"stats")
reference <- stats |> filter(method=="stan") |>
  select(model,parameter,stan_mean=mean,stan_sd=sd,stan_mcse=mcse)
agreement <- stats |> left_join(reference,by=c("model","parameter")) |>
  mutate(mean_diff=mean-stan_mean, diff_sd=mean_diff/stan_sd,
         diff_mcse=mean_diff/sqrt(mcse^2+stan_mcse^2))
summary <- chains |> group_by(model,method) |>
  summarise(seconds=sum(seconds),divergences=sum(divergences),depth_hits=sum(depth_hits),
            min_bfmi=min(bfmi),mean_steps=mean(steps),mean_accept=mean(accept),.groups="drop") |>
  left_join(agreement |> group_by(model,method) |>
    summarise(max_rhat=max(rhat),min_bulk=min(bulk),min_tail=min(tail),
              worst_shift=max(abs(diff_sd)),worst_mcse=max(abs(diff_mcse)),
              .groups="drop"),by=c("model","method")) |>
  mutate(ess_sec=min_bulk/seconds)
print(as.data.frame(summary),digits=4,row.names=FALSE)
stopifnot(all(is.finite(as.matrix(summary[,-(1:2)]))),
          all(summary$max_rhat<1.01),all(summary$min_bulk>=400),
          all(summary$min_tail>=400),all(summary$min_bfmi>.3),
          all(summary$divergences==0),all(summary$depth_hits==0))
write.csv(summary,"results/summary.csv",row.names=FALSE)
write.csv(chains,"results/chains.csv",row.names=FALSE)
write.csv(agreement,"results/posteriors.csv",row.names=FALSE)
write.csv(agreement |> filter(!is.na(truth)), "results/effects.csv", row.names=FALSE)
