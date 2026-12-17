//! Low-roll proposals for a hand that should already clear the blind.
//! Input consists of a detached public hand and a subset. The only returned
//! quantities are observables on hypothetical cash-out screens and differences
//! of public card statistics. Never accept a live state, tape or actual seed.
use jackdaw_core::{action::{Action,LowPreview},game::Game,card::Facing,rng::RollBound,
    area::AreaId,hand_eval::HandType,state::Phase};
use jackdaw_env::mask::{ActionMask,Legality};
use pyo3::{prelude::*,types::PyBytes,exceptions::PyValueError};
use rayon::prelude::*;
const D:usize=16;
#[global_allocator] static STORES: mimalloc::MiMalloc=mimalloc::MiMalloc;
fn describe(root:&Game,next:&Game,mask:usize)->Option<[f64;D]>{
    let s=next.gs.sim.last_score?;
    let a=&next.gs.areas;
    if next.gs.phase!=Phase::RoundEval || s.debuffed {return None;}
    let mut out=[0.;D];
    out[0]=mask as f64;
    out[1]=s.hand_type.index() as f64;
    out[2]=s.total;
    out[3]=next.gs.dollars+next.gs.sim.pending_cashout;
    out[4]=a.consumables().len() as f64;
    out[5]=a.jokers().len() as f64;
    out[6]=0.;
    for j in a.jokers().iter(){
        let old=root.gs.areas.jokers().iter().find(|x|x.sort_id==j.sort_id);
        if !old.is_some_and(|x|x.center==j.center){out[6]+=1.;}
        if !j.debuff{
            let b=&j.ability;
            out[7]+=b.extra.table().and_then(|t|t.num("chips")).unwrap_or(0.);
            out[8]+=b.mult;
            out[9]+=b.x_mult.max(1.).ln();
        }
    }
    let held=root.gs.areas.hand();
    for area in AreaId::PLAYING {
        for c in a.get(area).iter(){
            out[10]+=1.;
            out[11]+=c.ability.perma_bonus;
            if held.iter().any(|old|old.sort_id==c.sort_id &&
              (old.center!=c.center||old.edition!=c.edition||old.seal!=c.seal)){out[12]+=1.;}
        }
    }
    for h in HandType::ALL {out[13]+=next.gs.hand(h).level;}
    out[14]=next.gs.dollars;
    out[15]=next.gs.sim.pending_cashout;
    if out.iter().any(|q|!q.is_finite()){return None;}
    Some(out)
}
fn run(text:&str,bits:usize,verify:bool)->Result<Vec<f64>,String>{
    let public:serde_json::Value=serde_json::from_str(text).map_err(|e|e.to_string())?;
    if public["format"]!="jackdaw.player_view/1" || public["run"]["stake"]!=8 ||
       public["run"]["win_ante"]!=8 || !public["run"]["challenge"].is_null() ||
       public.get("seed").is_some()||public.get("rng").is_some(){
        return Err("need public gold state".into());
    }
    let mut g=Game::from_player_view(&public,None,Some("FINISH22KNOWN")).map_err(|e|e.to_string())?.game;
    g.set_roll_bound(Some(RollBound::Low));
    let a=&g.gs.areas;
    let h=a.hand().len();
    if g.gs.phase!=Phase::SelectingHand || !(1..=10).contains(&h) ||
        a.hand().iter().chain(a.jokers().iter()).any(|c|c.facing==Facing::Back){
        return Ok(vec![]);
    }
    let goal=g.gs.blind.as_ref().ok_or("missing blind")?.chips;
    let need=(goal-g.gs.chips).max(1.);
    let mask=ActionMask::of(&g,Legality::Vanilla);
    let forced=a.hand().iter().enumerate().filter(|(_,c)|g.bell_required(c)).fold(0usize,|u,(i,_)|u|1<<i);
    let size=1usize<<h;
    if bits>=size || bits==0{return Err("invalid reference subset".into());}
    let mut data=vec![];
    let mut scratch=LowPreview::default();
    let mut next=g.clone();
    for key in std::iter::once(bits).chain((1..size).filter(|x|*x!=bits)){
        if key!=bits && data.is_empty(){break;}
        let len=key.count_ones() as usize;
        if len<mask.min_card_select || len>mask.max_card_select.min(5) || key&forced!=forced{continue;}
        let selected:Vec<_>=(0..h).filter(|j|key&(1<<j)!=0).collect();
        if selected.iter().any(|&j|!mask.card_mask[j]){continue;}
        let Some(low)=scratch.score(&g,selected.clone()) else{continue};
        if !low.total.is_finite() || low.total<need || low.debuffed {continue;}
        next.clone_from(&g);
        next.step(&Action::PlayHand(selected)).map_err(|e|e.to_string())?;
        let Some(row)=describe(&g,&next,key) else{continue};
        if verify && (row[2]!=low.total || row[1]!=low.hand_type.index() as f64){
            return Err("public partial and full preview disagree".into());
        }
        if row[2]>=need{data.extend_from_slice(&row);}
    }
    Ok(data)
}
#[pyfunction]
fn evaluate<'py>(py:Python<'py>,views:Vec<String>,original:Vec<usize>,verify:bool)->PyResult<Vec<Bound<'py,PyBytes>>>{
    if views.len()!=original.len() || views.len()>512{return Err(PyValueError::new_err("request size"))}
    let scores=views.par_iter().zip(original.par_iter()).map(|(v,&m)|run(v,m,verify)).collect::<Result<Vec<_>,String>>().map_err(PyValueError::new_err)?;
    Ok(scores.into_iter().map(|buf|{
        let raw=unsafe{std::slice::from_raw_parts(buf.as_ptr().cast::<u8>(),buf.len()*8)};
        PyBytes::new(py,raw)
    }).collect())
}
#[pymodule]
fn gold_jd(m:&Bound<'_,PyModule>)->PyResult<()>{m.add_function(wrap_pyfunction!(evaluate,m)?)?;Ok(())}
