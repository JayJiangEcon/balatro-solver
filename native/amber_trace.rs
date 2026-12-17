    // Opt in before a real or hypothetical play in an active Amber Acorn.
    // set_record_scoring records the public scoring display beside the run.
    fn watch_score(&mut self, ids:Vec<usize>)->PyResult<()>{
        let map=order(self.lanes.len(),&ids)?;
        for (j,s) in self.lanes.iter_mut().enumerate(){
            if map[j]==usize::MAX{continue}
            let gs=&s.g.gs;
            if gs.phase!=jackdaw_core::state::Phase::SelectingHand ||
               !gs.blind.as_ref().is_some_and(|b|!b.disabled && b.key.is_some_and(|k|k.key()=="bl_final_acorn")){
                return Err(err("requires an active Amber Acorn"))
            }
            if s.g.record_scoring(){return Err(err("already watching"))}
            s.g.set_record_scoring(true);
        }
        Ok(())
    }
    // Join the animation to the displayed slot only within a single post-play
    // view. Expose no card identifiers, target, Joker name, or mechanic tag.
    // Only explicit positive chip, +Mult and xMult pop-ups qualify. Amounts
    // are deliberately coarse to avoid using invisible decimal precision.
    fn read_score(&mut self, ids:Vec<usize>)->PyResult<Vec<Vec<(usize,u8,i32)>>>{
        let _=order(self.lanes.len(),&ids)?;
        let mut result=Vec::with_capacity(ids.len());
        for j in ids{
            let s=&mut self.lanes[j];
            if !s.g.record_scoring(){return Err(err("turn not recorded"))}
            let v=s.g.player_view(KEY);
            let jokers=v["jokers"].as_array().ok_or_else(||err("joker display"))?;
            let mut trace=Vec::new();
            if let Some(events)=v["last_play"]["events"].as_array(){
                for e in events{
                    if e["kind"]!="joker" && e["kind"]!="edition"{continue}
                    if e["card"].is_null(){continue}
                    let Some(index)=jokers.iter().position(|q|q["id"]==e["card"]) else{continue};
                    for (code,key) in ["chips","mult","x_mult"].iter().copied().enumerate(){
                        if let Some(x)=e[key].as_f64(){
                            if x.is_finite() && x>(if code==2{1.0}else{0.0}){
                                let shown=if code==2{(x*10.).round()}else{x.round()};
                                trace.push((index,code as u8,shown.clamp(0.,9999.) as i32));
                            }
                        }
                    }
                }
            }
            s.g.set_record_scoring(false);
            result.push(trace);
        }
        Ok(result)
    }
