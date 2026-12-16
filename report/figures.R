library(ggplot2)
library(dplyr)
library(tidyr)
library(gt)
options(warn=2)
read_result <- function(name) read.csv(file.path("..","results",paste0(name,".csv")))
results <- read_result("summary")
checks <- read_result("checks")
env <- read_result("environment")
effects <- read_result("effects")
runs <- read_result("runs")
post <- read_result("posteriors")
speed <- results |> select(model,method,seconds) |>
  pivot_wider(names_from=method,values_from=seconds) |>
  mutate(ratio=dense/sparse)
bench <- read_result("gradient-times") |> group_by(model,layout) |>
  summarise(us=median(microseconds),.groups="drop") |>
  pivot_wider(names_from=layout,values_from=us)
num <- function(x,n=2) formatC(x,format="f",digits=n,big.mark=",")
ratio <- function(key) paste0(num(speed$ratio[speed$model==key]),"×")
peak <- function(x) format(max(x),scientific=TRUE,digits=3)
external <- "fisheries" %in% results$method
stopifnot(nrow(runs)==4*nrow(results),max(results$max_rhat)<1.01,
          all(results$divergences==0),all(results$depth_hits==0),
          all(checks$max_grad<1e-4),all(checks$min_eigen>0),
          all(checks$max_stan_grad<1e-7),all(checks$max_dense_error<1e-8),
          all(runs$draws==1500),all(runs$warmup==1000),all(runs$delta==.9))
method_names <- c(sparse="Rust sparse",dense="Rust dense",fisheries="Fisheries NUTS",stan="CmdStan")
models <- c(car="Survey counts",neighbor="Scallop growth")
ink <- "#14283a"
teal <- "#006c71"
rust <- "#b2481e"
pal <- c(sparse=teal,dense="#677f91",fisheries="#4b538a",stan=rust)
theme_set(ggthemes::theme_few(base_size=14) +
   theme(text=element_text(color=ink),panel.border=element_blank(),
         axis.text=element_text(color="#34505d"),strip.background=element_blank(),
         strip.text=element_text(face="bold",size=13,hjust=0),
         panel.grid.major.y=element_line(colour="#dce8eb"),
         plot.margin=margin(12,16,12,12),legend.position="bottom"))
timing_plot <- function() {
  df <- results |> mutate(key=factor(method, levels=rev(names(method_names))),
                           case=factor(models[model],levels=models))
  ggplot(df,aes(seconds,key,fill=method)) +
    geom_col(width=.58) +
    geom_text(aes(label=sprintf("%.2f s",seconds)),hjust=-.15,color=ink,size=4) +
    scale_fill_manual(values=pal,guide="none") +
    scale_y_discrete(labels=method_names) +
    scale_x_continuous(expand=expansion(mult=c(0,.26))) +
    facet_wrap(~case,ncol=1) +
    theme(panel.grid.major.y=element_blank(),panel.grid.major.x=element_line(colour="#dce8eb")) +
    labs(x="Elapsed seconds for four chains", y=NULL)
}
survey_plot <- function() {
  d <- jsonlite::read_json("../data/car.json",simplifyVector=TRUE)
  s <- post |> filter(model=="car",method=="sparse",startsWith(parameter,"Log rate"))
  stopifnot(nrow(s)==225)
  # For a log rate, exp(mean) is the geometric posterior mean.
  df <- expand.grid(east=1:15,north=1:15) |>
    mutate(Observed=d$y/d$effort,Estimated=exp(s$mean)) |>
    pivot_longer(c(Observed,Estimated),names_to="kind",values_to="rate") |>
    mutate(kind=factor(kind,levels=c("Observed","Estimated"),
                       labels=c("Observed catch per effort","Fitted rate per effort")))
  ggplot(df,aes(east,north,fill=rate)) +
    geom_tile(colour="white",linewidth=.17) + facet_wrap(~kind,nrow=1) +
    scale_fill_viridis_c(option="D",direction=-1, name="Fish per effort unit") +
    scale_x_continuous(breaks=c(1,5,10,15),expand=c(0,0)) +
    scale_y_continuous(breaks=c(1,5,10,15),expand=c(0,0)) +
    coord_equal() + labs(x="Survey column",y="Survey row") +
    theme(legend.key.width=grid::unit(1.6,"cm"))
}
point <- function(key,model_name) {
  effects |> filter(model==model_name,method=="sparse",parameter==key)
}
hab <- point("Habitat effect","car")
crowd <- point("Crowding effect (mm)","neighbor")
growth_plot <- function() {
  d <- jsonlite::read_json("../data/neighbor.json",simplifyVector=TRUE)
  b <- effects |> filter(model=="neighbor",method=="sparse") |> pull(mean)
  load <- exp(b[4]*d$log_b[d$col_idx]-b[5]*d$z)
  csum <- c(0,cumsum(load))
  pressure <- diff(csum[d$start])
  df <- tibble(crowding=pressure-mean(pressure),growth=d$growth-b[2]*d$x)
  ggplot(df,aes(crowding,growth)) +
    geom_point(colour=teal,alpha=.48,size=1.65) +
    geom_abline(intercept=b[1],slope=b[3],linewidth=1.1,colour=rust) +
    labs(x="Crowding relative to the juvenile average",y="Adjusted growth (mm per year)")
}
styled <- function(tbl,id) {
  gt(tbl,id=id) |> tab_options(table.width=pct(100), table.font.size=px(15),
    table.font.color=ink, column_labels.background.color="#dcebed",
    column_labels.font.weight="bold",data_row.padding=px(6),
    table.border.top.color=teal,table.border.bottom.color=teal)
}
effect_table <- function(key) {
  d <- effects |> filter(model==key,method=="sparse") |>
    transmute(Effect=parameter, Input=num(truth,2), Rust=num(mean,3),
              Stan=num(stan_mean,3), Interval=sprintf("%.2f to %.2f",lower,upper))
  styled(d,paste0(key,"effects")) |> cols_align("right",-Effect) |>
    cols_label(Interval="Rust 95% interval")
}
diag_table <- function(key) {
  results |> filter(model==key) |>
    arrange(match(method,names(method_names))) |>
    transmute(Engine=method_names[method],Seconds=num(seconds,3),
              Rhat=num(max_rhat,4),Bulk=num(min_bulk,0),Tail=num(min_tail,0),
              Rate=num(ess_sec,0)) |>
    styled(paste0(key,"diagnostics")) |> cols_align("right",-Engine) |>
    cols_label(Rhat="Max R̂",Bulk="Bulk ESS",Tail="Tail ESS",Rate="ESS/s")
}
