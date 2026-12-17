//! Parallel decisions on Jackdaw 1.3.0. Only a player-view reconstruction
//! reaches the observation, mask and preview functions. No external engine.
use pyo3::{prelude::*,types::PyBytes,exceptions::PyValueError};
use rayon::prelude::*;
use jackdaw_core::{game::Game,run::RunSpec,canon};
use jackdaw_env::{action::{self,ActionType,FactoredAction,Selection},reward::StateSummary,mask::{ActionMask,Legality},red_deck,vfour};
type Info=(usize,usize,usize,bool,bool,usize);
type Command=[i32;7]; // type, local entity, up to five cards (-1 unused)
const KEY:u64=1230171;
fn err(x:impl std::fmt::Display)->PyErr{PyValueError::new_err(x.to_string())}
struct Position{g:Game,mask:ActionMask}
struct Seat{g:Game,free:usize,visible:Option<Position>}
fn sizes(g:&Game)->[usize;5]{
    let a=&g.gs.areas;
    [a.hand().len(),a.jokers().len(),a.consumables().len(),
    a.shop_jokers().len()+a.shop_vouchers().len()+a.shop_booster().len(),a.pack_cards().len()]
}
fn rebuild(g:&Game,seed:&str)->Result<Game,String>{
    Game::from_player_view(&g.player_view(KEY),None,Some(seed)).map(|p|p.game).map_err(|e|e.to_string())
}
impl Seat{
    fn new(g:Game,free:usize)->Self{Seat{g,free,visible:None}}
    fn status(&self)->Info{
        let s=StateSummary::of(&self.g);
        (s.phase as usize,s.ante as usize,s.blind_on_deck.map_or(3,|b|b.index()),s.won,s.done||s.won,self.free)
    }
    fn project(&mut self)->Result<(),String>{
        if self.visible.is_none(){
            let g=rebuild(&self.g,"PUBLICJ1")?;
            let mut mask=ActionMask::of(&g,Legality::Vanilla);
            if self.free>=3{mask.forbid_free_moves();}
            if sizes(&g)!=sizes(&self.g){return Err("inconsistent public area sizes".into())}
            self.visible=Some(Position{g,mask});
        }
        Ok(())
    }
    fn step(&mut self,cmd:&Command)->Result<(),String>{
        let action_type=ActionType::from_index(cmd[0] as usize).ok_or("type")?;
        let mut f=FactoredAction::new(action_type);
        if cmd[1]>=0{f.entity_target=Some(cmd[1] as u32)}
        let cards:Vec<_>=cmd[2..].iter().filter(|&&v|v>=0).map(|&v|v as usize).collect();
        if !cards.is_empty(){f.card_target=Some(Selection::new(&cards).ok_or("cards")?)}
        let a=action::to_engine(&f,&self.g).map_err(|e|e.to_string())?;
        self.g.step(&a).map_err(|e|format!("{:?} {:?} {e}",self.status(),cmd))?;
        self.free=if action_type.is_free(){self.free+1}else{0};
        self.visible=None;
        Ok(())
    }
}
#[pyclass]
struct Batch{lanes:Vec<Seat>}
fn order(n:usize,ids:&[usize])->PyResult<Vec<usize>>{
    let mut map=vec![usize::MAX;n];
    for (i,&j) in ids.iter().enumerate(){
        if j>=n || map[j]!=usize::MAX{return Err(err("out-of-range or duplicate lane"))}
        map[j]=i;
    }
    Ok(map)
}
fn bytes<'py>(py:Python<'py>,x:&[f32])->Bound<'py,PyBytes>{
    // PyBytes copies the plain native float array, owned by this call.
    let raw=unsafe{std::slice::from_raw_parts(x.as_ptr().cast::<u8>(),std::mem::size_of_val(x))};
    PyBytes::new(py,raw)
}
#[pymethods]
impl Batch{
    #[new]
    fn new(decks:Vec<String>,seeds:Vec<String>)->PyResult<Self>{
        if decks.len()!=seeds.len(){return Err(err("seed count"))}
        let lanes=decks.into_par_iter().zip(seeds.into_par_iter()).map(|(name,seed)|{
            if !matches!(name.as_str(),"red"|"blue"|"yellow"|"green"|"black"|"magic"|"nebula"|"ghost"|"abandoned"|"checkered"|"zodiac"|"painted"|"anaglyph"|"plasma"|"erratic"){return Err("standard decks only".to_string())}
            let back=jackdaw_data::center_by_key(&format!("b_{name}")).ok_or("deck")?;
            let g=Game::new_run(&RunSpec{back,seed,stake:8,challenge:None})?;
            Ok(Seat::new(g,0))
        }).collect::<Result<_,String>>().map_err(err)?;
        Ok(Self{lanes})
    }
    fn status(&self)->Vec<Info>{self.lanes.iter().map(Seat::status).collect()}
    fn hashes(&self,ids:Vec<usize>)->Vec<String>{
        ids.par_iter().map(|&j|canon::digest(&self.lanes[j].g.snapshot())).collect()
    }
    fn views(&self,ids:Vec<usize>)->Vec<String>{
        ids.par_iter().map(|&j|self.lanes[j].g.player_view(KEY).to_string()).collect()
    }
    fn fork(&self,ids:Vec<usize>,seeds:Vec<String>)->PyResult<Self>{
        if ids.len()!=seeds.len(){return Err(err("fork length"))}
        let lanes=ids.into_par_iter().zip(seeds.into_par_iter()).map(|(j,seed)|{
            let s=&self.lanes[j];
            Ok(Seat::new(rebuild(&s.g,&seed)?,s.free))
        }).collect::<Result<_,String>>().map_err(err)?;
        Ok(Self{lanes})
    }
    fn copy(&self,ids:Vec<usize>)->Self{
        let lanes=ids.into_par_iter().map(|j|{
            let s=&self.lanes[j];
            Seat::new(s.g.clone(),s.free)
        }).collect();
        Self{lanes}
    }
    fn replay(&mut self,tapes:Vec<Vec<Command>>)->PyResult<Vec<Info>>{
        if self.lanes.len()!=tapes.len(){return Err(err("tape count"))}
        self.lanes.par_iter_mut().zip(tapes.par_iter()).enumerate().try_for_each(|(i,(s,tape))|{
            for (k,cmd) in tape.iter().enumerate(){s.step(cmd).map_err(|e|format!("replay {i} step {k} {e}"))?;}
            Ok::<(),String>(())
        }).map_err(err)?;
        Ok(self.status())
    }
    fn step(&mut self,ids:Vec<usize>,cmds:Vec<Command>)->PyResult<Vec<Info>>{
        if ids.len()!=cmds.len(){return Err(err("input counts"))}
        let map=order(self.lanes.len(),&ids)?;
        self.lanes.par_iter_mut().enumerate().try_for_each(|(j,s)|{
            if map[j]!=usize::MAX{s.step(&cmds[map[j]]).map_err(|e|format!("lane {j} {e}"))?;}
            Ok::<(),String>(())
        }).map_err(err)?;
        Ok(ids.iter().map(|&j|self.lanes[j].status()).collect())
    }
    fn observe<'py>(&mut self,py:Python<'py>,ids:Vec<usize>)->PyResult<([usize;5],Bound<'py,PyBytes>,Bound<'py,PyBytes>)>{
        let map=order(self.lanes.len(),&ids)?;
        self.lanes.par_iter_mut().enumerate().try_for_each(|(j,s)|{
            if map[j]!=usize::MAX{s.project().map_err(|e|format!("projection {j} {e}"))?;}
            Ok::<(),String>(())
        }).map_err(err)?;
        let mut shape=[1;5];
        for &j in &ids{
            let t=sizes(&self.lanes[j].visible.as_ref().unwrap().g);
            for k in 0..5{shape[k]=shape[k].max(t[k])}
        }
        if shape[0]>64{return Err(err("reference preview implementation supports 64 hand slots"))}
        let e=shape.iter().sum::<usize>();
        let mut widths=vfour::ENTITY_WIDTHS; widths[1]=vfour::D_JOKER_V3; let size=235+shape.iter().zip(widths).map(|(r,d)|r*d).sum::<usize>()+5;
        let width=size+116+e*4+3;
        let mw=23*(1+e);
        let mut x=vec![0f32;ids.len()*width];
        let mut masks=vec![0u8;ids.len()*mw];
        x.par_chunks_mut(width).zip(masks.par_chunks_mut(mw)).zip(ids.par_iter()).for_each_init(
        vfour::Encoder::new,|enc,((row,m),&j)|{
            let v=self.lanes[j].visible.as_ref().unwrap();
            let g=&v.g;
            enc.encode_padded_v3(&g.gs,shape,&mut row[..size]);
            vfour::encode_extra_global(&g.gs,&mut row[size..size+116]);
            let (tm,em)=m.split_at_mut(23);
            red_deck::encode(g,&v.mask,shape,tm,em,&mut row[size+116..width-3]); intersect_use_button(g,&self.lanes[j].g,shape,tm,em);
            let a=&g.gs.areas;
            row[width-3]=a.shop_jokers().len() as f32;
            row[width-2]=a.shop_vouchers().len() as f32;
            row[width-1]=v.mask.forced_card.map_or(-1.,|k|k as f32);
        });
        Ok((shape,bytes(py,&x),PyBytes::new(py,&masks)))
    }
    // Complete PlayHand candidates only. No next-card previews are requested by search.
    // Input is the Cartesian product of public lanes and a common list of sorted subsets.
    fn finished<'py>(&self,py:Python<'py>,ids:Vec<usize>,width:usize,cmds:Vec<Command>)->PyResult<(Bound<'py,PyBytes>,Bound<'py,PyBytes>)>{
        use jackdaw_core::{action::LowPreview,state::Phase};
        if !(1..=64).contains(&width) || cmds.is_empty(){return Err(err("invalid hand width or empty action list"))}
        let rows:Vec<&Position>=ids.iter().map(|j|{
            self.lanes.get(*j).and_then(|s|s.visible.as_ref()).ok_or_else(||err("expected projected lane"))
        }).collect::<PyResult<_>>()?;
        let picks:Vec<Vec<usize>>=cmds.iter().map(|a|{
            let x:Vec<usize>=a[2..].iter().copied().filter(|i|*i>=0).map(|i|i as usize).collect();
            if a[0]!=0 || a[1]!=-1 || x.is_empty() || x.iter().any(|i|*i>=width) ||
                !x.windows(2).all(|y|y[0]<y[1]) {return Err(err("expected sorted complete play"))}
            Ok(x)
        }).collect::<PyResult<_>>()?;
        let n=rows.len().checked_mul(picks.len()).ok_or_else(||err("size overflow"))?;
        if n>262144{return Err(err("excessive request"))}
        let mut values=vec![0f32;n*8];
        let mut legal=vec![0u8;n];
        values.par_chunks_mut(8).zip(legal.par_iter_mut()).enumerate().for_each_init(
            LowPreview::default,|scratch,(index,(out,ok))|{
                let v=rows[index/picks.len()];
                let sel=&picks[index%picks.len()];
                let lo=v.mask.min_card_select.min(v.mask.max_card_select.min(5).min(width));
                if sel.len()<lo || v.mask.forced_card.is_some_and(|j|!sel.contains(&j)){return}
                *ok=1;
                if v.g.gs.phase!=Phase::SelectingHand{return}
                let blind=v.g.gs.blind.as_ref().map_or(0.0,|b|b.chips);
                let need=(blind-v.g.gs.chips).max(1.0);
                if let Some(s)=scratch.score(&v.g,sel.clone()){
                    let clean=|x:f64| if x.is_finite(){x.max(0.0)}else{0.0};
                    let total=clean(s.total);
                    out[0]=1.;
                    out[1]=((1.+total).ln()/15.) as f32;
                    out[2]=((1.+clean(s.chips)).ln()/10.) as f32;
                    out[3]=((1.+clean(s.mult)).ln()/10.) as f32;
                    out[4]=(total/need).clamp(0.,2.) as f32;
                    out[5]=if total>=need {1.}else{0.};
                    out[6]=if s.debuffed {1.}else{0.};
                }
            });
        Ok((bytes(py,&values),PyBytes::new(py,&legal)))
    }

    fn pointer<'py>(&self,py:Python<'py>,ids:Vec<usize>,shape:[usize;5],cmds:Vec<Command>)->PyResult<(Bound<'py,PyBytes>,Bound<'py,PyBytes>)>{
        if ids.len()!=cmds.len() || shape[0]>64{return Err(err("pointer batch"))}
        let n=shape[0]+1;
        let mut pv=vec![0f32;ids.len()*n*12];
        let mut masks=vec![0u8;ids.len()*n];
        pv.par_chunks_mut(n*12).zip(masks.par_chunks_mut(n)).zip(ids.par_iter().zip(cmds.par_iter())).try_for_each(|((feat,m),(&j,cmd))|{
            let v=self.lanes[j].visible.as_ref().ok_or("missing public projection")?;
            let (cm,stop)=m.split_at_mut(n-1);
            red_deck::pointer(&v.g,&v.mask,cmd[0] as usize,cmd[1].max(0) as usize,shape,&cmd[2..],cm,&mut stop[0],feat);
            Ok::<(),&str>(())
        }).map_err(err)?;
        Ok((bytes(py,&pv),PyBytes::new(py,&masks)))
    }
}
#[pymodule]
fn gold_jd(m:&Bound<'_,PyModule>)->PyResult<()>{
    m.add_class::<Batch>()?;
    m.add("engine","8a26e59a9675eb4bb63a3ae94ca9cf43f1e6e975")?;
    m.add("actions",jackdaw_env::ACTION_VERSION)?;
    Ok(())
}

#[global_allocator] static ALLOCATOR: mimalloc::MiMalloc=mimalloc::MiMalloc;

include!("acorn_button.rs");
