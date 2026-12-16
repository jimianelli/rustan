perf <- read_result("sim-performance")
acc <- read_result("sim-accuracy")
stopifnot(all(perf$n==1000),all(acc$n[acc$sample=="All"]==1000),
          all(acc$coverage>=0 & acc$coverage<=100),all(perf$median_s>0))
primary <- filter(acc,sample=="All")
sim_model <- function(key) {
  perf |> filter(model==key) |> arrange(match(method,names(method_names))) |>
    transmute(Sampler=method_names[method],Pass=paste0(passed,"/1000"),
              Median=num(median_s,2), Range=sprintf("%.2f–%.2f",p10,p90),
              Hours=num(total_s/3600,2)) |>
    styled(paste0(key,"timings")) |> cols_align("right",-Sampler) |>
    cols_label(Median="Median s",Range="10–90% (s)",Hours="Total h")
}
sim_accuracy <- function(key,subset_name="All"){
  acc |> filter(model==key,sample==subset_name) |>
    arrange(parameter,match(method,names(method_names))) |>
    transmute(Effect=paste0(parameter,"  ·  true value ",truth),
              Sampler=method_names[method],Bias=num(bias,4),RMSE=num(rmse,4),
              Coverage=paste0(num(coverage,1),"%"),Width=num(width,3)) |>
    group_by(Effect) |> styled(paste0(key,subset_name,"acc")) |>
    cols_align("right",c(Bias,RMSE,Coverage,Width)) |>
    tab_style(style=cell_fill(color="#e1eef1"),locations=cells_row_groups())
}
cov_plot <- function(){
  d <- primary |> mutate(effect=factor(parameter,levels=rev(unique(parameter))),
                         case=models[model],engine=factor(method,levels=names(method_names)))
  ggplot(d,aes(coverage,effect,color=engine,shape=engine)) +
    geom_vline(xintercept=95,linetype="dashed",colour="#687d86") +
    geom_point(position=position_dodge(width=.64),size=2.7)+
    facet_grid(case~.,scales="free_y",space="free_y") +
    scale_color_manual(values=pal,labels=method_names,name=NULL)+
    scale_shape_manual(values=c(sparse=16,dense=1,fisheries=17,stan=15),labels=method_names,name=NULL)+
    theme(legend.text=element_text(size=10),axis.text.y=element_text(size=10),
          strip.text.y=element_text(size=10))+
    labs(x="95% intervals containing the true value (%)",y=NULL)
}
cell_sim <- function(key,param,col) {
  primary |> filter(model==key,parameter==param,method=="sparse") |> pull(all_of(col))
}
sim_ratio <- function(key) {
  t <- filter(perf,model==key)
  num(t$median_s[t$method=="dense"]/t$median_s[t$method=="sparse"])
}
