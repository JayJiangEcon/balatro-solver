//! Visible hand-completion proposals. This extension cannot take a live Game,
//! a replay, a game seed or a learned score. Stop at the current public view.
//! The rank prior shortlists actions. Only independent continuations evaluate them.
use jackdaw_core::{action::LowPreview, game::Game, card::Facing, state::Phase,
    hand_eval::{EvalCard,HandType,EvalFlags,get_poker_hand_info}};
use jackdaw_env::mask::{ActionMask,Legality};
use pyo3::{prelude::*,types::PyBytes,exceptions::PyValueError};
use rayon::prelude::*;
const F:usize=12;
const D:usize=24;
#[global_allocator] static STORES: mimalloc::MiMalloc=mimalloc::MiMalloc;
#[derive(Clone,Copy,Default,Debug,PartialEq)]
struct Reach {
    // One best nominal score and all reachable hand families, including weaker plays.
    nominal:f64,
    support:u16,
}
impl Reach {
    fn add(&mut self,b:Reach){
        self.nominal=self.nominal.max(b.nominal);
        self.support|=b.support;
    }
}
#[derive(Clone)]
struct Candidate {
    mask:usize,
    draws:usize,
    row:[f64;D],
}
fn sequence(x:&mut u64,n:usize)->usize {
    // A reproducible proposal stream, independent of the game's RNG.
    *x=x.wrapping_add(0x9e3779b97f4a7c15);
    let mut v=*x;
    v=(v^(v>>30)).wrapping_mul(0xbf58476d1ce4e5b9);
    v=(v^(v>>27)).wrapping_mul(0x94d049bb133111eb);
    v^=v>>31;
    ((v as u128*n as u128)>>64) as usize
}
fn nominal(cards:&[EvalCard],flags:EvalFlags,scales:&[(f64,f64);F])->Reach{
    let info=get_poker_hand_info(cards,flags);
    let h=info.hand.expect("nonempty hand").index();
    let (base,mult)=scales[h];
    let mut score=base;
    for &i in info.scoring.as_slice(){
        score+=match cards[i as usize].id{
            None=>50.,Some(14)=>11.,Some(r)=>r.min(10) as f64,
        };
    }
    Reach{nominal:(score*mult).max(0.),support:1<<h}
}
fn populate(cards:&[EvalCard],h:usize,flags:EvalFlags,scales:&[(f64,f64);F],table:&mut [Reach]){
    // For a play requiring old cards S and prefix k of new draws, store
    // the utility at (k,S). Enumerate every play exactly once.
    let size=1<<h;
    table.fill(Reach::default());
    let mut picked=[cards[0];5];
    let n=cards.len();
    for a in 0..n {
        picked[0]=cards[a];
        let ma=1<<a;
        let loc=|mask:usize,last:usize| (last+1).saturating_sub(h)*size+(mask&(size-1));
        table[loc(ma,a)].add(nominal(&picked[..1],flags,scales));
        for b in a+1..n {
            picked[1]=cards[b];let mb=ma|1<<b;
            table[loc(mb,b)].add(nominal(&picked[..2],flags,scales));
            for c in b+1..n {
                picked[2]=cards[c];let mc=mb|1<<c;
                table[loc(mc,c)].add(nominal(&picked[..3],flags,scales));
                for d in c+1..n {
                    picked[3]=cards[d];let md=mc|1<<d;
                    table[loc(md,d)].add(nominal(&picked[..4],flags,scales));
                    for e in d+1..n {
                        picked[4]=cards[e];let me=md|1<<e;
                        table[loc(me,e)].add(nominal(&picked,flags,scales));
                    }
                }
            }
        }
    }
    // Subset max/union transforms, then the prefix max/union.
    for i in 0..h {
        let half=1<<i;
        for chunk in table.chunks_exact_mut(2*half) {
            let (lo,hi)=chunk.split_at_mut(half);
            for (dst,src) in hi.iter_mut().zip(lo.iter()){dst.add(*src)}
        }
    }
    for i in size..table.len(){let earlier=table[i-size];table[i].add(earlier)}
}
fn slow(cards:&[EvalCard],flags:EvalFlags,scales:&[(f64,f64);F])->Reach{
    let mut best=Reach::default();
    for m in 1usize..(1<<cards.len()){
        if m.count_ones()>5{continue}
        let x:Vec<_>=cards.iter().enumerate().filter(|(i,_)|m&(1<<i)!=0).map(|(_,v)|*v).collect();
        best.add(nominal(&x,flags,scales));
    }
    best
}
fn make(text:&str,mut key:u64,worlds:usize,verify:bool)->Result<Vec<f64>,String>{
    let v:serde_json::Value=serde_json::from_str(text).map_err(|e|e.to_string())?;
    if v["format"]!="jackdaw.player_view/1" || v["run"]["stake"]!=8 || v["run"]["win_ante"]!=8
       || !v["run"]["challenge"].is_null() || v.get("seed").is_some() || v.get("rng").is_some(){
        return Err("not a gold public view".to_string())
    }
    let g=Game::from_player_view(&v,None,Some("PUBLICJ1")).map_err(|e|e.to_string())?.game;
    let a=&g.gs.areas;let h=a.hand().len();
    if !(1..=10).contains(&h) || g.gs.phase!=Phase::SelectingHand ||
       a.hand().iter().chain(a.jokers().iter()).any(|c|c.facing==Facing::Back)||
       a.hand().iter().any(|c|g.bell_required(c)!=c.ability.forced_selection) {return Ok(vec![])}
    let flags=g.eval_flags();
    let scales=HandType::ALL.map(|t|{let s=g.gs.hand(t);(s.chips,s.mult)});
    let hand=g.eval_cards(a.hand());
    let mut source:Vec<_>=a.deck().iter().map(|c|g.eval_cards(std::iter::once(c))[0]).collect();
    // Canonicalize the multiset. No order from any deck is preserved.
    source.sort_by(|x,y|x.id.cmp(&y.id).then(x.flush_suits.cmp(&y.flush_suits)).then(x.nominal.total_cmp(&y.nominal)));
    let b=g.gs.blind.as_ref().ok_or("missing blind")?;
    let need=(b.chips-g.gs.chips).max(1.);
    let serpent=v["blind"]["key"]=="bl_serpent" && !b.disabled;
    let mask=ActionMask::of(&g,Legality::Vanilla);
    let mandatory=a.hand().iter().enumerate().filter(|(_,c)|g.bell_required(c)).fold(0usize,|q,(i,_)|q|1<<i);
    let size=1usize<<h;
    let mut scratch=LowPreview::default();
    let mut options=vec![];
    for bits in 1usize..size{
        let k=bits.count_ones() as usize;
        if k<mask.min_card_select || k>mask.max_card_select.min(5) || bits&mandatory!=mandatory{continue}
        let sel:Vec<_>=(0..h).filter(|i|bits&(1<<i)!=0).collect();
        if sel.iter().any(|&j|!mask.card_mask[j]){continue}
        let Some(s)=scratch.score(&g,sel.clone()) else{continue};
        let mut row=[0.;D];
        let t=s.hand_type.index();
        row[0]=bits as f64;row[1]=t as f64;row[2]=if s.total.is_finite(){s.total.max(0.)}else{0.};
        row[3]=need;row[4]=s.debuffed as u8 as f64;row[5]=k as f64;
        let draw=if serpent{3}else{(g.gs.hand_size as usize).saturating_sub(h-k)}.min(5).min(source.len());
        row[6]=draw as f64;
        let body:Vec<_>=sel.iter().map(|&j|hand[j]).collect();
        row[7]=nominal(&body,flags,&scales).nominal;
        options.push(Candidate{mask:bits,draws:draw,row});
    }
    let max_draw=options.iter().map(|c|c.draws).max().unwrap_or(0);
    let mut table=vec![Reach::default();(1+max_draw)*size];
    let mut cards=hand.to_vec();
    let mut shuf=source.clone();
    for rep in 0..worlds {
        shuf.copy_from_slice(&source);
        cards.truncate(h);
        for i in 0..max_draw{
            let j=i+sequence(&mut key,source.len()-i);
            shuf.swap(i,j);
            cards.push(shuf[i]);
        }
        populate(&cards,h,flags,&scales,&mut table);
        for c in &mut options {
            let result=table[c.draws*size+(size-1-c.mask)];
            if verify && rep==0 {
                let left:Vec<_>=cards[..h+c.draws].iter().enumerate().filter(|(j,_)|c.mask&(1<<j)==0).map(|(_,q)|*q).collect();
                if result!=slow(&left,flags,&scales){return Err("draw DP disagreement".to_string())}
            }
            c.row[8]+=result.nominal;
            c.row[9]+=result.nominal.ln_1p();
            c.row[10]+=result.nominal*result.nominal;
            c.row[11]=c.row[11].max(result.nominal);
            for t in 0..F {c.row[12+t]+=((result.support>>t)&1) as f64}
        }
    }
    let mut flat=Vec::with_capacity(options.len()*D);
    for mut c in options {
        for j in (8..11).chain(12..D){c.row[j]/=worlds as f64;}
        flat.extend_from_slice(&c.row);
    }
    Ok(flat)
}
#[pyfunction]
fn draws<'py>(py:Python<'py>,views:Vec<String>,keys:Vec<u64>,count:usize,verify:bool)->PyResult<Vec<Bound<'py,PyBytes>>>{
    if !(1..=128).contains(&count)||keys.len()!=views.len()||views.len()>1024{return Err(PyValueError::new_err("request shape"))}
    let rows=views.par_iter().zip(keys.par_iter()).map(|(v,&k)|make(v,k,count,verify)).collect::<Result<Vec<_>,String>>().map_err(PyValueError::new_err)?;
    Ok(rows.into_iter().map(|row|{
        let raw=unsafe{std::slice::from_raw_parts(row.as_ptr().cast::<u8>(),row.len()*8)};
        PyBytes::new(py,raw)
    }).collect())
}
#[pymodule]
fn gold_jd(m:&Bound<'_,PyModule>)->PyResult<()>{m.add_function(wrap_pyfunction!(draws,m)?)?;Ok(())}
