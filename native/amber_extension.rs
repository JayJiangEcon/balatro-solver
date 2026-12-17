    // Posterior samples for the last blind. Inputs are a player view with
    // fully masked jokers, and hypothetical assignments drawn only from
    // cards visible before the boss shuffled them. No real game or seed.
    #[staticmethod]
    fn acorn(view:&str, assignments:Vec<String>, free:usize, draw:u32)->PyResult<Self>{
        if assignments.is_empty() || assignments.len()>4096 || free>3 {
            return Err(err("invalid posterior size or click budget"))
        }
        let raw:serde_json::Value=serde_json::from_str(view).map_err(err)?;
        if raw["format"]!="jackdaw.player_view/1" || raw["run"]["stake"]!=8 ||
           raw["run"]["win_ante"]!=8 || !raw["run"]["challenge"].is_null() ||
           raw["phase"]!="selecting_hand" || raw["blind"]["key"]!="bl_final_acorn" ||
           raw["blind"]["disabled"]!=false || raw["game"]["ante"]!=8 ||
           raw.get("seed").is_some() || raw.get("rng").is_some(){
            return Err(err("expected public acorn hand"))
        }
        let fog=raw["jokers"].as_array().ok_or_else(||err("no array"))?;
        if !fog.iter().all(|j|j["face_down"]==true && j["key"].is_null() && j["ability"].is_null()
            && j["edition"].is_null() && j["stickers"].is_null() && j["seal"].is_null()){
            return Err(err("expected masked joker slots"))
        }
        let rows=assignments.into_par_iter().enumerate().map(|(rep,txt)|{
            let mut cards:Vec<serde_json::Value>=serde_json::from_str(&txt).map_err(|e|e.to_string())?;
            if cards.len()!=fog.len(){return Err("joker count".to_string())}
            for (hyp,mask) in cards.iter_mut().zip(fog){
                if hyp.get("id").is_some() || hyp["face_down"]!=false || hyp["key"].is_null() ||
                   hyp["ability"].is_null() || hyp["shape"]!=mask["shape"] ||
                   hyp["sellable"]!=mask["sellable"]{
                    return Err("incompatible assumed joker".to_string())
                }
                hyp["shaking"]=mask["shaking"].clone();
            }
            let mut v=raw.clone();
            v["jokers"]=serde_json::Value::Array(cards);
            let mut serial=1u64;
            for key in ["jokers","hand","play","consumables"]{
                if let Some(array)=v[key].as_array_mut(){
                    for item in array{
                        item["id"]=serial.into();
                        serial+=1;
                    }
                }
            }
            let fill=format!("BELIEF{draw}S{rep}");
            let g=Game::from_player_view(&v,None,Some(&fill)).map_err(|e|e.to_string())?.game;
            let mut mask=ActionMask::of(&g,Legality::Vanilla);
            if free>=3{mask.forbid_free_moves()}
            let visible=Some(Position{g:g.clone(),mask});
            Ok(Seat{visible,..Seat::new(g,free)})
        }).collect::<Result<_,String>>().map_err(err)?;
        Ok(Self{lanes:rows})
    }

    // Retain visible progress of the assumed worlds only. Never emit a
    // stable physical id; public slots may be indistinguishable.
    fn signal(&self)->Vec<String>{
        self.lanes.par_iter().map(|s|{
            let mut v=s.g.player_view(KEY);
            if let Some(cards)=v["jokers"].as_array_mut(){
                for x in cards{
                    if let Some(obj)=x.as_object_mut(){obj.remove("id");}
                }
            }
            serde_json::json!([v["last_score"],v["jokers"],v["phase"]]).to_string()
        }).collect()
    }
