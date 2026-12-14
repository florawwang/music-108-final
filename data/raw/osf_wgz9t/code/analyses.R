## A couple notes on terminology differences between this and the paper:
## In the paper, what we call the Pearce Wiggins (PW) corpus is here referred to as the Hanson Pearce (hp) corpus
## Also the item numbers used in this data are not the same as the published numbers. 
## (See new_melody_numbers.csv for a translation between old and new numbering schemes.)

library(reshape2)
library(tidyverse)
library(mlogit)
library(entropy)
library(plotrix)

# original human data

hc_data <- read.csv("HC_data.csv")
hc_data$constraint <- "high"
hc_data$item_num <- substr(hc_data$code,3,4)
lc_data <- read.csv("LC_data.csv")
lc_data$constraint <- "low"
lc_data$item_num <- substr(lc_data$code,3,4)
colnames(lc_data) <- colnames(hc_data)

all_data <- rbind(hc_data,lc_data)
all_data$scaleDegree <- as.factor(paste("sd",all_data$scaleDegree,sep=""))
all_data$inkey <- ifelse(all_data$scaleDegree %in% c("sd1","sd3","sd5","sd6","sd8","sd10","sd12"),1,0)
all_data <- all_data[!(all_data$item_num %in% c(1,4,26)),]
all_data <- all_data[all_data$scaleDegree!="sdFALSE",]
all_data$constraint <- as.factor(all_data$constraint)
all_data <- droplevels(all_data)

code_levels <- levels(all_data$code)

all_data$scaleDegree2 <- all_data$scaleDegree
levels(all_data$scaleDegree2) <- c(levels(all_data$scaleDegree2),"ook")
all_data[all_data$inkey==0,"scaleDegree2"] <- "ook"
all_data <- droplevels(all_data)
sd_levels <- levels(all_data$scaleDegree2)

all_data$trialcode <- with(all_data,paste(subject,code,scaleDegree2,sep=""))

# need to get midi numbers onto all_data
all_data <- as.tibble(all_data)

note_names <- c("C2", "C#2", "D2", "D#2", "E2", "F2", "F#2", "G2", "G#2", "A2", "A#2", "B2", "C3", "C#3", "D3", "D#3", "E3", "F3", "F#3", "G3", "G#3", "A3", "A#3", "B3", "C4", "C#4", "D4", "D#4", "E4", "F4", "F#4", "G4", "G#4", "A4", "A#4", "B4", "C5", "C#5", "D5", "D#5", "E5", "F5", "F#5", "G5", "G#5", "A5", "A#5", "B5")
midinum_names <- as_tibble(list(midinum=36:83,name=note_names))



all_data <- left_join(all_data, midinum_names, by = c("noteOctave" = "name")) %>%
  mutate(
    sex = case_when(grepl("m",file) ~ "M",
                    TRUE ~ "F")
  )

all_data <- all_data %>% mutate(
  midinum = as.double(midinum),
  midinum = case_when(sex=="F" ~ midinum,
                      sex=="M" ~ midinum + 12)
)

human_responses <- all_data %>% group_by(code,midinum) %>% summarise(chosen = n()) %>% mutate(prop.chosen = chosen/sum(chosen))

human_avgs <- all_data %>% group_by(code, scaleDegree2) %>% 
  summarise(chosen = n()) %>% mutate(prop.chosen = chosen/sum(chosen)) %>% 
  complete(code, scaleDegree2) %>% 
  mutate(
    prop.chosen = case_when(is.na(prop.chosen) ~ 0,
                            TRUE ~ prop.chosen),
    constraint = substr(code,1,2)
  ) %>% group_by(constraint,scaleDegree2) %>% summarize(prop.chosen = mean(prop.chosen)) %>%
  filter(scaleDegree2!="ook")

human_avgs$scaleDegree2 <- factor(human_avgs$scaleDegree2, levels = c("sd1","sd3","sd5","sd6","sd8","sd10","sd12"))

human_SEs <- all_data %>% mutate(code=as.character(code)) %>% group_by(code, scaleDegree2) %>% 
  summarise(chosen = n()) %>% mutate(prop.chosen = chosen/sum(chosen)) %>% 
  complete(code, scaleDegree2) %>% 
  mutate(
    prop.chosen = case_when(is.na(prop.chosen) ~ 0,
                            TRUE ~ prop.chosen),
    constraint = substr(code,1,2)
  ) %>% group_by(constraint,scaleDegree2) %>% summarize(prop.chosen = std.error(prop.chosen)) %>%
  filter(scaleDegree2!="ook")


human_SEs$scaleDegree2 <- factor(human_SEs$scaleDegree2, levels = c("sd1","sd3","sd5","sd6","sd8","sd10","sd12"))


# Are you curious whether people are more in tune at singing white-piano-key notes than black-piano-key notes?
all_data <- all_data %>% mutate(
  accident = grepl("#",note,fixed=TRUE)
) 

all_data %>% group_by(accident) %>% summarize(centsOff = mean(centsOff))

t.test(all_data %>% filter(accident==TRUE) %>% select(centsOff) %>% data.frame,
       all_data %>% filter(!accident) %>% select(centsOff) %>% data.frame)

# create the data shape needed for mlogit analyses
all_subject_trials <- with(subset(all_data,scaleDegree2!="ook"),tapply(rep(1,nrow(subset(all_data,scaleDegree2!="ook"))),list(subject=subject,code=code),mean))
  # matrix of which melody codes exist for which subjects
all_subject_trials <- melt(all_subject_trials)
all_subject_trials <- subset(all_subject_trials,!is.na(value))

mlogit_data <- rep(as.matrix(all_subject_trials[,1:2]),each=7)
dim(mlogit_data) <- c(nrow(all_subject_trials)*7,2)
mlogit_data <- as.data.frame(mlogit_data)
colnames(mlogit_data) <- c("subject","code")
mlogit_data$outcome <- as.factor(sd_levels[1:7])
mlogit_data$trialcode <- with(mlogit_data,paste(subject,code, outcome,sep=""))
mlogit_data$choice <- ifelse(!is.na(match(mlogit_data$trialcode,all_data$trialcode)),1,0)
mlogit_data$subjitemcode <- with(mlogit_data,paste(subject,code,sep=""))

#############
# Experiment 2 data (AN)
#############

dat2 <- read.csv("exp2_data.csv")
dat2$constraint <- ifelse(dat2$condition=="AC","high","low")
dat2$item_num <- dat2$itemNum

dat2$scaleDegree <- as.factor(paste("sd",dat2$scaleDegree,sep=""))
dat2$inkey <- ifelse(dat2$scaleDegree %in% c("sd1","sd3","sd5","sd6","sd8","sd10","sd12"),1,0)
dat2 <- dat2[!(dat2$item_num %in% c(1,4,26)),]
dat2 <- dat2[dat2$scaleDegree!="sdFALSE",]
dat2$constraint <- as.factor(dat2$constraint)
dat2 <- droplevels(dat2)

dat2 <- subset(dat2,MIDI!=0)

dat2$scaleDegree2 <- dat2$scaleDegree
levels(dat2$scaleDegree2) <- c(levels(dat2$scaleDegree2),"ook")
dat2[dat2$inkey==0,"scaleDegree2"] <- "ook"
dat2 <- droplevels(dat2)

dat2$subject <- paste("s",trimws(dat2$ID,"both"),sep="")
dat2$code <- with(dat2,gsub(pattern = "([HL]C[0-9]+)am*","\\1",x = item))

dat2$trialcode <- with(dat2,paste(subject,code,scaleDegree2,sep=""))

dat2 <- as.tibble(dat2) %>% mutate(
  MIDI = as.double(MIDI),
  midinum = case_when(sex=="F" ~ MIDI,
                      sex=="M" ~ MIDI + 12)
)

human_responses2 <- dat2 %>% group_by(code,midinum) %>% summarise(chosen = n()) %>% mutate(prop.chosen2 = chosen/sum(chosen))

human_avgs2 <- dat2 %>% group_by(code, scaleDegree2) %>% 
  summarise(chosen = n()) %>% mutate(prop.chosen = chosen/sum(chosen)) %>% 
  complete(code, scaleDegree2) %>% 
  mutate(
    prop.chosen = case_when(is.na(prop.chosen) ~ 0,
                            TRUE ~ prop.chosen),
    constraint = substr(code,1,2)
  ) %>% group_by(constraint,scaleDegree2) %>% summarize(prop.chosen = mean(prop.chosen)) %>%
  filter(scaleDegree2!="ook")

human_avgs2$scaleDegree2 <- factor(human_avgs2$scaleDegree2, levels = c("sd1","sd3","sd5","sd6","sd8","sd10","sd12"))

human_SEs2 <- dat2 %>% group_by(code, scaleDegree2) %>% 
  summarise(chosen = n()) %>% mutate(prop.chosen = chosen/sum(chosen)) %>% 
  complete(code, scaleDegree2) %>% 
  mutate(
    prop.chosen = case_when(is.na(prop.chosen) ~ 0,
                            TRUE ~ prop.chosen),
    constraint = substr(code,1,2)
  ) %>% group_by(constraint,scaleDegree2) %>% summarize(prop.chosen = std.error(prop.chosen)) %>%
  filter(scaleDegree2!="ook")

human_SEs2$scaleDegree2 <- factor(human_SEs2$scaleDegree2, levels = c("sd1","sd3","sd5","sd6","sd8","sd10","sd12"))


all_subject_trials2 <- with(subset(dat2,scaleDegree2!="ook"),tapply(rep(1,nrow(subset(dat2,scaleDegree2!="ook"))),list(subject=subject,code=code),mean))
# matrix of which melody codes exist for which subjects
all_subject_trials2 <- melt(all_subject_trials2)
all_subject_trials2 <- subset(all_subject_trials2,!is.na(value))

mlogit_data2 <- rep(as.matrix(all_subject_trials2[,1:2]),each=7)
dim(mlogit_data2) <- c(nrow(all_subject_trials2)*7,2)
mlogit_data2 <- as.data.frame(mlogit_data2)
colnames(mlogit_data2) <- c("subject","code")
mlogit_data2$outcome <- as.factor(sd_levels[1:7])
mlogit_data2$trialcode <- with(mlogit_data2,paste(subject,code, outcome,sep=""))
mlogit_data2$choice <- ifelse(!is.na(match(mlogit_data2$trialcode,dat2$trialcode)),1,0)
mlogit_data2$subjitemcode <- with(mlogit_data2,paste(subject,code,sep=""))

#############
# Set up the model predictors
#############

###### IDyOM trained on hp corpus w/ linked viewpoint

pitch.data <- read.table("25-cpitch-cpintfref%cpint-22_23_24-nil-melody-nil-1-both-nil-t-nil-c-nil-t-t-x-3.dat",sep=" ",header=TRUE)

stem.lens <- read.table("melody stem lengths.txt",sep=" ",header=TRUE)
stem.lens$AC01 <- NA
stem.lens$NC01 <- NA
tmp <- as.numeric(stem.lens[1,as.character(pitch.data$melody.name)])
pitch.data$target <- pitch.data$note.id==tmp+1
pitch.data <-subset(pitch.data,target)
  #IDyOM makes predictions for all notes in the melody, we only care about the last one
pitch.data$melody.name <- sapply(pitch.data$melody.name,function(x){sub("AC0?","HC",x)})
pitch.data$melody.name <- sapply(pitch.data$melody.name,function(x){sub("NC0?","LC",x)})

tonics <- rep(pitch.data[match(code_levels[1:45],pitch.data$melody.name),"cpitch"],2)
tonics_list <- as.list(tonics)
names(tonics_list) <- code_levels
# offsets_list <- lapply(tonics_list,function(x){return(x-60)})

###### IDyOM trained on Essen corpus w/ linked viewpoint

idyom.essen.data <- read.table("25-cpitch-cpintfref%cpint-1_2_3_4_5_6_7_8_9_10_11_12_13_14_15_16_17_18_19_20_21_36-nil-melody-nil-1-both-nil-t-nil-c-nil-t-t-x-3.dat",sep=" ",header=TRUE)

tmp <- as.numeric(stem.lens[1,as.character(idyom.essen.data$melody.name)])
idyom.essen.data$target <- idyom.essen.data$note.id==tmp+1
idyom.essen.data <-subset(idyom.essen.data,target)
idyom.essen.data$melody.name <- sapply(idyom.essen.data$melody.name,function(x){sub("AC0?","HC",x)})
idyom.essen.data$melody.name <- sapply(idyom.essen.data$melody.name,function(x){sub("NC0?","LC",x)})

###### IDyOM trained on hp corpus w/ UNlinked viewpoint

idyom.hp.unlinked.data <- read.table("25-cpitch-cpintfref_cpint-22_23_24-nil-melody-nil-1-both-nil-t-nil-c-nil-t-t-x-3.dat",sep=" ",header=TRUE)

tmp <- as.numeric(stem.lens[1,as.character(idyom.hp.unlinked.data$melody.name)])
idyom.hp.unlinked.data$target <- idyom.hp.unlinked.data$note.id==tmp+1
idyom.hp.unlinked.data <-subset(idyom.hp.unlinked.data,target)
idyom.hp.unlinked.data$melody.name <- sapply(idyom.hp.unlinked.data$melody.name,function(x){sub("AC0?","HC",x)})
idyom.hp.unlinked.data$melody.name <- sapply(idyom.hp.unlinked.data$melody.name,function(x){sub("NC0?","LC",x)})

###### IDyOM trained on Essen corpus w/ UNlinked viewpoint

idyom.essen.unlinked.data <- read.table("25-cpitch-cpintfref_cpint-1_2_3_4_5_6_7_8_9_10_11_12_13_14_15_16_17_18_19_20_21_36-nil-melody-nil-1-both-nil-t-nil-c-nil-t-t-x-3.dat",sep=" ",header=TRUE)

tmp <- as.numeric(stem.lens[1,as.character(idyom.essen.unlinked.data$melody.name)])
idyom.essen.unlinked.data$target <- idyom.essen.unlinked.data$note.id==tmp+1
idyom.essen.unlinked.data <-subset(idyom.essen.unlinked.data,target)
idyom.essen.unlinked.data$melody.name <- sapply(idyom.essen.unlinked.data$melody.name,function(x){sub("AC0?","HC",x)})
idyom.essen.unlinked.data$melody.name <- sapply(idyom.essen.unlinked.data$melody.name,function(x){sub("NC0?","LC",x)})

###### Temperley original parameters
temperley <- read.csv("Temperley_logProbabilities.csv",header=F)
temperley$cond <- substr(temperley$V1,1,2)
temperley$itemnum<- as.numeric(substr(temperley$V1,3,4))
temperley$midinum<- as.numeric(substr(temperley$V1,6,7))
temperley$melody <- with(temperley,paste(cond,itemnum,sep=''))
temperley$MelodyMidinum <- with(temperley,paste(melody,midinum,sep='-'))

# Temperley Hansen-Pearce corpus parameters
temperley.hp <- read.csv("Temperley.hp_logProbabilities.csv",header=F)
temperley.hp$cond <- substr(temperley.hp$V1,1,2)
temperley.hp$itemnum<- as.numeric(substr(temperley.hp$V1,3,4))
temperley.hp$midinum<- as.numeric(substr(temperley.hp$V1,6,7))
temperley.hp$melody <- with(temperley.hp,paste(cond,itemnum,sep=''))
temperley.hp$MelodyMidinum <- with(temperley.hp,paste(melody,midinum,sep='-'))

# Temperley-given-the key with original (Essen) parameters
temperley.key <- read.csv("logProbabilities_with_keys.csv",header=F)
temperley.key$cond <- substr(temperley.key$V1,1,2)
temperley.key$itemnum<- as.numeric(substr(temperley.key$V1,3,4))
temperley.key$midinum<- as.numeric(substr(temperley.key$V1,6,7))
temperley.key$melody <- with(temperley.key,paste(cond,itemnum,sep=''))
temperley.key$MelodyMidinum <- with(temperley.key,paste(melody,midinum,sep='-'))

# Temperley-given-the key with hp corpus parameters
temperley.key.hp <- read.csv("hp_logProbabilities_with_keys.csv",header=F)
temperley.key.hp$cond <- substr(temperley.key.hp$V1,1,2)
temperley.key.hp$itemnum<- as.numeric(substr(temperley.key.hp$V1,3,4))
temperley.key.hp$midinum<- as.numeric(substr(temperley.key.hp$V1,6,7))
temperley.key.hp$melody <- with(temperley.key.hp,paste(cond,itemnum,sep=''))
temperley.key.hp$MelodyMidinum <- with(temperley.key.hp,paste(melody,midinum,sep='-'))


######

all_raw_data <- list()
errors <- list()
errors2 <- list()
tidy_raw_data <- list()

for(name in code_levels) {
  
  #name <- pitch.data[x,"melody.name"]
  
  all_raw_data[[name]] <- data.frame(row.names=47:83)
  all_raw_data[[name]]$midinum <- 47:83  
  all_raw_data[[name]]$idyom.hp <- as.numeric(pitch.data[pitch.data$melody.name==name,33:69]) # these are probabilities, not logprobs
  all_raw_data[[name]]$idyom.essen <- as.numeric(idyom.essen.data[idyom.essen.data$melody.name==name,35:71])
  all_raw_data[[name]]$idyom.hp.unlinked <- as.numeric(idyom.hp.unlinked.data[idyom.hp.unlinked.data$melody.name==name,37:73]) # these are probabilities, not logprobs
  all_raw_data[[name]]$idyom.essen.unlinked <- as.numeric(idyom.essen.unlinked.data[idyom.essen.unlinked.data$melody.name==name,39:75])
  all_raw_data[[name]]$temper.hp <- exp(temperley.key.hp[temperley.key.hp$melody==name,"V2"])
  all_raw_data[[name]]$temper.essen <- exp(temperley.key[temperley.key$melody==name,"V2"])
  all_raw_data[[name]]$temper.hp.nokey <- exp(temperley.hp[temperley.hp$melody==name,"V2"])
  all_raw_data[[name]]$temper.essen.nokey <- exp(temperley[temperley$melody==name,"V2"])
  all_raw_data[[name]] <- as.tibble(all_raw_data[[name]]) %>% mutate(code=name)
  all_raw_data[[name]] <- all_raw_data[[name]] %>% left_join(filter(human_responses,code==name) %>% select(midinum,prop.chosen))
  all_raw_data[[name]] <- all_raw_data[[name]] %>% left_join(filter(human_responses2,code==name) %>% select(midinum,prop.chosen2))
  all_raw_data[[name]] <- all_raw_data[[name]] %>% mutate(prop.chosen = case_when(is.na(prop.chosen) ~ 0,
                                                                                  TRUE ~ prop.chosen),
                                                          prop.chosen2 = case_when(is.na(prop.chosen2) ~ 0,
                                                                                  TRUE ~ prop.chosen2)
                                                          )
  
  errors[[name]] <- all_raw_data[[name]] %>% summarise(
    error.idyom.hp = sum(abs(idyom.hp - prop.chosen))/2,
    error.idyom.essen = sum(abs(idyom.essen - prop.chosen))/2,
    error.temper.hp = sum(abs(temper.hp - prop.chosen))/2,
    error.temper.essen = sum(abs(temper.essen - prop.chosen))/2
    )
  errors[[name]]$code <- name
  
  errors2[[name]] <- all_raw_data[[name]] %>% summarise(
    error2.idyom.hp = sum(abs(idyom.hp - prop.chosen2))/2,
    error2.idyom.essen = sum(abs(idyom.essen - prop.chosen2))/2,
    error2.temper.hp = sum(abs(temper.hp - prop.chosen2))/2,
    error2.temper.essen = sum(abs(temper.essen - prop.chosen2))/2
  )
  errors2[[name]]$code <- name
  
  
  tidy_raw_data[[name]] <- melt(all_raw_data[[name]] %>% select(-code),id.vars=c("midinum"))
}

new_mel_nums <- read.csv("new_melody_numbers.csv",header=FALSE)
all_errors <- bind_rows(errors)
all_errors <- left_join(all_errors,new_mel_nums %>% select(V3:V6),by=c("code"="V5")) %>% arrange(V3, V4)
all_errors2 <- bind_rows(errors2)
all_errors2 <- left_join(all_errors2,new_mel_nums %>% select(V3:V6),by=c("code"="V5")) %>% arrange(V3, V4)
write_csv(all_errors %>% select(-code,-V3,-V4),"Exp 1 errors.csv")
write_csv(all_errors2 %>% select(-code,-V3,-V4),"Exp 2 errors.csv")


### Comparing entropy of human data with model predictions
entropies <- list()

for(name in code_levels) {
  entropies[[name]] <- all_raw_data[[name]] %>% select(-midinum,-code) %>% apply(2,entropy)
  entropies[[name]]$code <- name
}
all_entropies <- bind_rows(entropies)
all_entropies$constraint <- substr(all_entropies$code,1,2)

with(subset(all_entropies,constraint=="HC"),t.test(prop.chosen,idyom.hp))
with(subset(all_entropies,constraint=="HC"),t.test(prop.chosen,idyom.essen))
with(subset(all_entropies,constraint=="HC"),t.test(prop.chosen,temper.hp))
with(subset(all_entropies,constraint=="HC"),t.test(prop.chosen,temper.essen))

with(subset(all_entropies,constraint=="LC"),t.test(prop.chosen,idyom.hp))
with(subset(all_entropies,constraint=="LC"),t.test(prop.chosen,idyom.essen))
with(subset(all_entropies,constraint=="LC"),t.test(prop.chosen,temper.hp))
with(subset(all_entropies,constraint=="LC"),t.test(prop.chosen,temper.essen))

# Attach scale degrees to all_raw_data
sD_cycle <- c("sd1","ook","sd3","ook","sd5","sd6","ook","sd8","ook","sd10","ook","sd12")

calculate_sD <- function(MIDI,tonic) {
  sD <- (MIDI-tonic)%%12 + 1
  return(sD_cycle[sD])
}

for (name in names(all_raw_data)) {
  all_raw_data[[name]]$scaleDegree <- mapply(calculate_sD,all_raw_data[[name]]$midinum,tonics_list[[name]])
  all_raw_data[[name]]$code <- name
}

all_preds <- bind_rows(all_raw_data)

preds_summed <- all_preds %>% group_by(code,scaleDegree) %>% 
  summarize(
    idyom.hp = sum(idyom.hp),
    idyom.essen = sum(idyom.essen),
    idyom.hp.unlinked = sum(idyom.hp.unlinked),
    idyom.essen.unlinked = sum(idyom.essen.unlinked),
    temper.hp = sum(temper.hp),
    temper.essen = sum(temper.essen),
    temper.hp.nokey = sum(temper.hp.nokey),
    temper.essen.nokey = sum(temper.essen.nokey)
  )

preds_summed_log <- preds_summed %>% mutate(
  idyom.hp = log(idyom.hp),
  idyom.essen = log(idyom.essen),
  idyom.hp.unlinked = log(idyom.hp.unlinked),
  idyom.essen.unlinked = log(idyom.essen.unlinked),
  temper.hp = log(temper.hp),
  temper.essen = log(temper.essen),
  temper.hp.nokey = log(temper.hp.nokey),
  temper.essen.nokey = log(temper.essen.nokey)
)

#############
# mlogit analyses (Experiment 1)
#############

mlogit_data <- as.tibble(mlogit_data) %>% left_join(preds_summed_log,by=c("code"="code","outcome"="scaleDegree"))

MLOGIT <- mlogit.data(mlogit_data,shape="long",choice="choice",alt.var="outcome",id.var="subject",chid.var="subjitemcode",varying=c(13:20,22))

MLOGIT.HC <- mlogit.data(mlogit_data[grep("HC",mlogit_data$code),],shape="long",choice="choice",alt.var="outcome",id.var="subject",chid.var="subjitemcode",varying=c(13:20,22))

MLOGIT.LC <- mlogit.data(mlogit_data[grep("LC",mlogit_data$code),],shape="long",choice="choice",alt.var="outcome",id.var="subject",chid.var="subjitemcode",varying=c(13:20,22))

pred.models <- c(
  "idyom.hp",
  "idyom.essen",
  "idyom.hp.unlinked",
  "idyom.essen.unlinked",
  "temper.hp", # these are the models with the key given
  "temper.essen",
  "temper.hp.nokey",
  "temper.essen.nokey"
)

###### Individual model predictors, all data

all.idyom.hp <- mlogit(choice~0 + idyom.hp,data=MLOGIT,rpar=c(idyom.hp="n"),R=500,halton=NA,print.level=1,panel=TRUE,correlation = FALSE)
summary(all.idyom.hp)

all.idyom.essen <- mlogit(choice~0 + idyom.essen,data=MLOGIT,rpar=c(idyom.essen="n"),R=500,halton=NA,print.level=1,panel=TRUE,correlation = FALSE)
summary(all.idyom.essen)

all.idyom.hp.unlinked <- mlogit(choice~0 + idyom.hp.unlinked,data=MLOGIT,rpar=c(idyom.hp.unlinked="n"),R=500,halton=NA,print.level=1,panel=TRUE,correlation = FALSE)
summary(all.idyom.hp.unlinked)

all.idyom.essen.unlinked <- mlogit(choice~0 + idyom.essen.unlinked,data=MLOGIT,rpar=c(idyom.essen.unlinked="n"),R=500,halton=NA,print.level=1,panel=TRUE,correlation = FALSE)
summary(all.idyom.essen.unlinked)

all.temper.hp <- mlogit(choice~0 + temper.hp,data=MLOGIT,rpar=c(temper.hp="n"),R=500,halton=NA,print.level=1,panel=TRUE,correlation = FALSE)
summary(all.temper.hp)

all.temper.essen <- mlogit(choice~0 + temper.essen,data=MLOGIT,rpar=c(temper.essen="n"),R=500,halton=NA,print.level=1,panel=TRUE,correlation = FALSE)
summary(all.temper.essen)

all.temper.hp.nokey <- mlogit(choice~0 + temper.hp.nokey,data=MLOGIT,rpar=c(temper.hp.nokey="n"),R=500,halton=NA,print.level=1,panel=TRUE,correlation = FALSE)
summary(all.temper.hp.nokey)

all.temper.essen.nokey <- mlogit(choice~0 + temper.essen.nokey,data=MLOGIT,rpar=c(temper.essen.nokey="n"),R=500,halton=NA,print.level=1,panel=TRUE,correlation = FALSE)
summary(all.temper.essen.nokey)

###### Individual model predictors, LC data

LC.idyom.hp <- mlogit(choice~0 + idyom.hp,data=MLOGIT.LC,rpar=c(idyom.hp="n"),R=500,halton=NA,print.level=1,panel=TRUE,correlation = FALSE)
summary(LC.idyom.hp)

LC.idyom.essen <- mlogit(choice~0 + idyom.essen,data=MLOGIT.LC,rpar=c(idyom.essen="n"),R=500,halton=NA,print.level=1,panel=TRUE,correlation = FALSE)
summary(LC.idyom.essen)

LC.idyom.hp.unlinked <- mlogit(choice~0 + idyom.hp.unlinked,data=MLOGIT.LC,rpar=c(idyom.hp.unlinked="n"),R=500,halton=NA,print.level=1,panel=TRUE,correlation = FALSE)
summary(LC.idyom.hp.unlinked)

LC.idyom.essen.unlinked <- mlogit(choice~0 + idyom.essen.unlinked,data=MLOGIT.LC,rpar=c(idyom.essen.unlinked="n"),R=500,halton=NA,print.level=1,panel=TRUE,correlation = FALSE)
summary(LC.idyom.essen.unlinked)

LC.temper.hp <- mlogit(choice~0 + temper.hp,data=MLOGIT.LC,rpar=c(temper.hp="n"),R=500,halton=NA,print.level=1,panel=TRUE,correlation = FALSE)
summary(LC.temper.hp)

LC.temper.essen <- mlogit(choice~0 + temper.essen,data=MLOGIT.LC,rpar=c(temper.essen="n"),R=500,halton=NA,print.level=1,panel=TRUE,correlation = FALSE)
summary(LC.temper.essen)

LC.temper.hp.nokey <- mlogit(choice~0 + temper.hp.nokey,data=MLOGIT.LC,rpar=c(temper.hp.nokey="n"),R=500,halton=NA,print.level=1,panel=TRUE,correlation = FALSE)
summary(LC.temper.hp.nokey)

LC.temper.essen.nokey <- mlogit(choice~0 + temper.essen.nokey,data=MLOGIT.LC,rpar=c(temper.essen.nokey="n"),R=500,halton=NA,print.level=1,panel=TRUE,correlation = FALSE)
summary(LC.temper.essen.nokey)

######
sapply(pred.models,function(x){eval(parse(text=paste("all.",x,"$logLik",sep="")))})


###### Crucial comparisons, all data

all.idyom.temper.hp <- mlogit(choice~0 + idyom.hp + temper.hp,data=MLOGIT,rpar=c(idyom.hp="n", temper.hp="n"),R=500,halton=NA,print.level=1,panel=TRUE,correlation = FALSE)
summary(all.idyom.temper.hp)

all.idyom.temper.essen <- mlogit(choice~0 + idyom.essen + temper.essen,data=MLOGIT,rpar=c(idyom.essen="n", temper.essen="n"),R=500,halton=NA,print.level=1,panel=TRUE,correlation = FALSE)
summary(all.idyom.temper.essen)

###### Crucial comparisons, LC data

LC.all.idyom.temper.hp <- mlogit(choice~0 + idyom.hp + temper.hp,data=MLOGIT.LC,rpar=c(idyom.hp="n", temper.hp="n"),R=500,halton=NA,print.level=1,panel=TRUE,correlation = FALSE)
summary(LC.all.idyom.temper.hp)

LC.idyom.temper.essen <- mlogit(choice~0 + idyom.essen + temper.essen,data=MLOGIT.LC,rpar=c(idyom.essen="n", temper.essen="n"),R=500,halton=NA,print.level=1,panel=TRUE,correlation = FALSE)
summary(LC.idyom.temper.essen)


#############
# mlogit analyses (Experiment 2)
#############

mlogit_data2 <- as.tibble(mlogit_data2) %>% left_join(preds_summed_log,by=c("code"="code","outcome"="scaleDegree"))

MLOGIT2 <- mlogit.data(mlogit_data2,shape="long",choice="choice",alt.var="outcome",id.var="subject",chid.var="subjitemcode",varying=c(13:20,22))

MLOGIT.HC2 <- mlogit.data(mlogit_data2[grep("HC",mlogit_data2$code),],shape="long",choice="choice",alt.var="outcome",id.var="subject",chid.var="subjitemcode",varying=c(13:20,22))

MLOGIT.LC2 <- mlogit.data(mlogit_data2[grep("LC",mlogit_data2$code),],shape="long",choice="choice",alt.var="outcome",id.var="subject",chid.var="subjitemcode",varying=c(13:20,22))

###### Individual model predictors, all data (Experiment 2)

all.idyom.hp2 <- mlogit(choice~0 + idyom.hp,data=MLOGIT2,rpar=c(idyom.hp="n"),R=500,halton=NA,print.level=1,panel=TRUE,correlation = FALSE)
summary(all.idyom.hp2)

all.idyom.essen2 <- mlogit(choice~0 + idyom.essen,data=MLOGIT2,rpar=c(idyom.essen="n"),R=500,halton=NA,print.level=1,panel=TRUE,correlation = FALSE)
summary(all.idyom.essen2)

all.idyom.hp.unlinked2 <- mlogit(choice~0 + idyom.hp.unlinked,data=MLOGIT2,rpar=c(idyom.hp.unlinked="n"),R=500,halton=NA,print.level=1,panel=TRUE,correlation = FALSE)
summary(all.idyom.hp.unlinked2)

all.idyom.essen.unlinked2 <- mlogit(choice~0 + idyom.essen.unlinked,data=MLOGIT2,rpar=c(idyom.essen.unlinked="n"),R=500,halton=NA,print.level=1,panel=TRUE,correlation = FALSE)
summary(all.idyom.essen.unlinked2)

all.temper.hp2 <- mlogit(choice~0 + temper.hp,data=MLOGIT2,rpar=c(temper.hp="n"),R=500,halton=NA,print.level=1,panel=TRUE,correlation = FALSE)
summary(all.temper.hp2)

all.temper.essen2 <- mlogit(choice~0 + temper.essen,data=MLOGIT2,rpar=c(temper.essen="n"),R=500,halton=NA,print.level=1,panel=TRUE,correlation = FALSE)
summary(all.temper.essen2)

all.temper.hp.nokey2 <- mlogit(choice~0 + temper.hp.nokey,data=MLOGIT2,rpar=c(temper.hp.nokey="n"),R=500,halton=NA,print.level=1,panel=TRUE,correlation = FALSE)
summary(all.temper.hp.nokey2)

all.temper.essen.nokey2 <- mlogit(choice~0 + temper.essen.nokey,data=MLOGIT2,rpar=c(temper.essen.nokey="n"),R=500,halton=NA,print.level=1,panel=TRUE,correlation = FALSE)
summary(all.temper.essen.nokey2)

###### Individual model predictors, LC data (Experiment 2)

LC.idyom.hp2 <- mlogit(choice~0 + idyom.hp,data=MLOGIT.LC2,rpar=c(idyom.hp="n"),R=500,halton=NA,print.level=1,panel=TRUE,correlation = FALSE)
summary(LC.idyom.hp2)

LC.idyom.essen2 <- mlogit(choice~0 + idyom.essen,data=MLOGIT.LC2,rpar=c(idyom.essen="n"),R=500,halton=NA,print.level=1,panel=TRUE,correlation = FALSE)
summary(LC.idyom.essen2)

LC.idyom.hp.unlinked2 <- mlogit(choice~0 + idyom.hp.unlinked,data=MLOGIT.LC2,rpar=c(idyom.hp.unlinked="n"),R=500,halton=NA,print.level=1,panel=TRUE,correlation = FALSE)
summary(LC.idyom.hp.unlinked2)

LC.idyom.essen.unlinked2 <- mlogit(choice~0 + idyom.essen.unlinked,data=MLOGIT.LC2,rpar=c(idyom.essen.unlinked="n"),R=500,halton=NA,print.level=1,panel=TRUE,correlation = FALSE)
summary(LC.idyom.essen.unlinked2)

LC.temper.hp2 <- mlogit(choice~0 + temper.hp,data=MLOGIT.LC2,rpar=c(temper.hp="n"),R=500,halton=NA,print.level=1,panel=TRUE,correlation = FALSE)
summary(LC.temper.hp2)

LC.temper.essen2 <- mlogit(choice~0 + temper.essen,data=MLOGIT.LC2,rpar=c(temper.essen="n"),R=500,halton=NA,print.level=1,panel=TRUE,correlation = FALSE)
summary(LC.temper.essen2)

LC.temper.hp.nokey2 <- mlogit(choice~0 + temper.hp.nokey,data=MLOGIT.LC2,rpar=c(temper.hp.nokey="n"),R=500,halton=NA,print.level=1,panel=TRUE,correlation = FALSE)
summary(LC.temper.hp.nokey2)

LC.temper.essen.nokey2 <- mlogit(choice~0 + temper.essen.nokey,data=MLOGIT.LC2,rpar=c(temper.essen.nokey="n"),R=500,halton=NA,print.level=1,panel=TRUE,correlation = FALSE)
summary(LC.temper.essen.nokey2)

######
sapply(pred.models,function(x){eval(parse(text=paste("all.",x,"2$logLik",sep="")))})


###### Crucial comparisons, all data (Experiment 2)

all.idyom.temper.hp2 <- mlogit(choice~0 + idyom.hp + temper.hp,data=MLOGIT2,rpar=c(idyom.hp="n", temper.hp="n"),R=500,halton=NA,print.level=1,panel=TRUE,correlation = FALSE)
summary(all.idyom.temper.hp2)

all.idyom.temper.essen2 <- mlogit(choice~0 + idyom.essen + temper.essen,data=MLOGIT2,rpar=c(idyom.essen="n", temper.essen="n"),R=500,halton=NA,print.level=1,panel=TRUE,correlation = FALSE)
summary(all.idyom.temper.essen2)

###### Crucial comparisons, LC data (Experiment 2)

LC.all.idyom.temper.hp2 <- mlogit(choice~0 + idyom.hp + temper.hp,data=MLOGIT.LC2,rpar=c(idyom.hp="n", temper.hp="n"),R=500,halton=NA,print.level=1,panel=TRUE,correlation = FALSE)
summary(LC.all.idyom.temper.hp2)

LC.idyom.temper.essen2 <- mlogit(choice~0 + idyom.essen + temper.essen,data=MLOGIT.LC2,rpar=c(idyom.essen="n", temper.essen="n"),R=500,halton=NA,print.level=1,panel=TRUE,correlation = FALSE)
summary(LC.idyom.temper.essen2)

