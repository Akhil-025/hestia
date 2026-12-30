(() => {
  'use strict';
  const root = document.getElementById('olympus');
  const panel = document.getElementById('o-panel'), dialog = document.getElementById('o-dialog');
  const input = document.getElementById('o-text');
  const preview = root.hasAttribute('data-preview');
  const roster = [
    ["Athena", "Papers & citations", "Study", "Search your library or find papers to cite.", "Find scientific papers on bifacial solar panels", "Search my documents for heat exchangers", "documents"],
    ["Hephaestus", "Calculations, CAD & simulation", "Study", "Check a calculation, plot measurements or work through a design.", "Convert 18 kW to horsepower", "Plot sin(x) from 0 to 6.28", "work"],
    ["Artemis", "Goals & habits", "Planning", "Check your progress and decide what to tackle next.", "Which goals are behind schedule?", "Show my habits", "habits"],
    ["Hermes", "Mail & appointments", "Planning", "Read your inbox or prepare a message for review.", "Check my mail", "What meetings do I have tomorrow?", "calendar"],
    ["Apollo", "Sleep, exercise & health", "Life", "Review sleep and training records together.", "How much did I sleep this week?", "Show my workouts", "apollo"],
    ["Hecate", "Tasks across the Pantheon", "Planning", "Bring several specialists into one task and follow the handoffs in Council.", "Team: check my calendar and my deadlines for next week", "Research heat exchangers and make an ODT about it", "team"],
    ["Hestia", "Daily briefing & conversation", "Planning", "Pick up an earlier conversation or see what needs attention today.", "Show my daily briefing", "What did we talk about yesterday?", "today"],
    ["Tethys", "Windows & installed apps", "Tools", "Check the laptop, its storage and the software available here.", "Is LibreOffice installed on this laptop?", "How much disk space is free?", "command"],
    ["Prometheus", "Web search & sources", "Study", "Look up a topic online and follow the results back to their sources.", "Search the web for ASHRAE student conferences", "Search the web for open heat transfer datasets", "search"],
    ["Mnemosyne", "Notes & memory", "Study", "Recall an earlier decision or look for a detail in your notes.", "Search everything you know for solar energy", "Show my notes about the pump design", "notes"],
    ["Metis", "Writing & editing", "Study", "Draft a report, revise a paragraph or prepare an editable document.", "Make an ODT called Lab notes: Experimental setup", "Make an ODP called Design review: Test results", "documents"],
    ["Orpheus", "Music, images & narration", "Tools", "Turn a script into narration or explore an idea in pictures.", "Make a mind map of heat transfer", "Narrate this: The experiment began at noon.", "studio"],
    ["Iris", "Photos & video", "Tools", "Search indexed photos by their contents or read text in an image.", "Find photos of mountains", "Show my recent photos", "search"],
    ["Ares", "Decisions & trade-offs", "Planning", "Compare two options and look for weaknesses in a plan.", "Analyse the risks of commuting by bike", "What were the outcomes of my past decisions?", "activity"],
    ["Oracle", "Workload & forecasts", "Planning", "Look ahead for busy weeks and deadlines that overlap.", "Which deadlines overlap this month?", "What is going to pile up in the next two weeks?", "calendar"],
    ["Chronos", "Calendar & reminders", "Planning", "Check your schedule or find uninterrupted time to work.", "When am I free for two hours this week?", "Show my reminders for tomorrow", "calendar"],
    ["Pluto", "Spending & investments", "Life", "Check spending against your budget and review your holdings.", "How much did I spend on travel this month?", "Show my portfolio", "portfolio"],
    ["Soteria", "Device security", "Tools", "Check the protection status of your connected devices.", "Show my security status", "Which devices need updates?", "soteria"],
    ["Aeolus", "Rooms & smart devices", "Tools", "Check paired home devices and readings from your rooms.", "Show my home dashboard", "Which lights are on?", "home"],
    ["Demeter", "Recipes & groceries", "Life", "Find a meal that uses ingredients already in your kitchen.", "What can I cook with rice and eggs?", "Show my pantry", "kitchen"],
    ["Charon", "Trips & itineraries", "Life", "Check travel plans, routes and expenses for a trip.", "Travel advice for Goa", "Show my upcoming trips", "calendar"],
    ["Dionysus", "Books, games & gatherings", "Life", "Find a book for the train or plan an evening with friends.", "Recommend a fast-paced Greek fantasy novel", "Show my game scores", "party"]
  ];
  const destinations = {team:'/team',devices:'/devices',command:'/command',home:'/home',apollo:'/apollo',soteria:'/soteria',kitchen:'/kitchen',studio:'/studio',work:'/work',live:'/live',board:'/board',party:'/party',screen:'/screen'};
  const tools = ['Today','Chat','Calendar','Activity','Command centre','Devices','Home','Team','Documents','Notes','History','Search','Facts','Graph','Work','Board','Live','Studio','Portfolio','Habits','Heatmap','Health','Moods','Apollo','Kitchen','Party','Soteria','Abilities','Overview','Settings'];
  const aliases = {'Command centre':'command',Abilities:'skills'};
  function button(label, action) {
    const b = document.createElement('button');
    b.type='button'; b.textContent=label; b.onclick=action;
    return b;
  }
  function open(title) {
    document.getElementById('o-title').textContent=title;
    panel.classList.remove('o-bio');
    panel.replaceChildren();
    if(!dialog.open) dialog.showModal();
    dialog.scrollTop=0;
  }
  function paragraph(text) {
    const p=document.createElement('p');p.textContent=text;panel.append(p);
  }
  function notice(title) {
    open(title);
    paragraph('This preview is offline. Open Hestia on your computer to use this tool.');
    panel.append(button('Browse the Pantheon',()=>directory('all')));
  }
  function navigate(key) {
    if(preview) return notice(tools.find(t=>(aliases[t]||t.toLowerCase())===key)||'Hestia');
    dialog.close();
    if(Object.hasOwn(destinations,key)) location.assign(destinations[key]);
    else jumpTo(key);
  }
  function profile(i) {
    const [name,role,group,intro,first,second,tool]=roster[i];
    open(name);
    panel.classList.add('o-bio');
    panel.append(Marks.of(name));
    paragraph(intro);
    const label=document.createElement('h3');
    label.textContent='Try asking';panel.append(label);
    for(const example of [first,second]){
      const use=button(example,()=>{
        if(input.value.trim() && input.value!==example && !confirm('Replace your unsent draft?'))return;
        dialog.close();input.value=example;input.focus();input.select();
      });
      use.className='o-choice';panel.append(use);
    }
    const toolLabel=tools.find(t=>(aliases[t]||t.toLowerCase())===tool);
    const go=button('Open '+(tool==='team'?'Council':toolLabel),()=>navigate(tool));go.className='o-tool';panel.append(go);
  }
  function member(i, featured) {
    const [name,role]=roster[i], b=button('',()=>profile(i));
    if(featured)b.className='o-deity';
    b.append(Marks.of(name));
    const title=document.createElement('b'), desc=document.createElement('small');
    title.textContent=name;desc.textContent=role;b.append(title,desc);
    return b;
  }
  function directory(mode) {
    open(mode==='all'?'The Pantheon':mode==='menu'?'All tools':'Search Olympus');
    const search=document.createElement('input'),list=document.createElement('div');
    search.id='o-filter';search.type='search';search.placeholder='Try Athena, papers or calendar';search.setAttribute('aria-label',search.placeholder);
    list.className='o-list';panel.append(search,list);
    function render() {
      list.replaceChildren();
      const match=t=>t.toLowerCase().includes(search.value.trim().toLowerCase());
      if(mode!=='menu')roster.forEach((entry,i)=>{if(match(entry.slice(0,6).join(' ')))list.append(member(i,false))});
      if(mode!=='all')tools.filter(match).forEach(t=>list.append(button(t,()=>navigate(aliases[t]||t.toLowerCase()))));
      if(!list.children.length)list.textContent='Nothing found. Try a shorter word.';
    }
    search.oninput=render;render();if(innerWidth>680)search.focus();
  }
  const date=root.querySelector('#o-date');
  const refreshDate=()=>{date.textContent=new Date().toLocaleDateString('en-GB',{weekday:'long',day:'numeric',month:'long'})};
  // Light or dark is one setting for every page; the dashboard's switch keeps it.
  const season=document.getElementById('o-season'), page=document.documentElement;
  const dark=()=>page.dataset.theme?page.dataset.theme==='dark':matchMedia('(prefers-color-scheme: dark)').matches;
  const nameSeason=()=>{season.textContent=dark()?'Light':'Dark';season.setAttribute('aria-label',dark()?'Switch to light colours':'Switch to dark colours')};
  nameSeason();new MutationObserver(nameSeason).observe(page,{attributes:true,attributeFilter:['data-theme']});
  season.onclick=()=>document.getElementById('themeToggle')?.click();
  const gallery=root.querySelector('.o-gallery');
  function browse(){
    root.scrollTop=root.querySelector('.o-temple').offsetTop;
    gallery.querySelector('button').focus({preventScroll:true});
  }
  for(const group of ['Study','Planning','Tools','Life']){
    const part=document.createElement('section'),head=document.createElement('h3');
    head.textContent=group;part.append(head);
    roster.forEach((entry,i)=>{if(entry[2]===group)part.append(member(i,true))});
    gallery.append(part);
  }
  // What is next, from your own data
  const day=document.getElementById('o-day');
  function line(label,value,key){
    const b=button('',()=>navigate(key));
    for(const text of [label,value]){const x=document.createElement('span');x.textContent=text;b.append(x)}
    return b;
  }
  function when(x){
    if(x.overdue)return 'overdue';
    const at=x.when||x.date;if(!at)return '';
    const d=new Date(x.when||x.date+'T00:00'),clock=x.when?d.toLocaleTimeString('en-IN',{hour:'numeric',minute:'2-digit'}):'';
    if(x.days_left===0)return clock||'today';
    if(x.days_left===1)return ('tomorrow '+clock).trim();
    return d.toLocaleDateString('en-IN',{day:'numeric',month:'short'});
  }
  async function today(){
    if(preview||root.hidden)return;
    let d;
    try{
      const r=await fetch('/api/dashboard/today',{headers:typeof apiKey==='string'&&apiKey?{'X-API-Key':apiKey}:{}});
      if(!r.ok)return;
      d=await r.json();
    }catch{return}
    const next=[...(d.agenda||[]).map(a=>({title:a.title||a.summary||a.text,when:a.when||a.start,days_left:0})),...(d.deadlines||[])].filter(x=>x.title).slice(0,4);
    const head=document.createElement('h2');head.textContent=next.length?'Coming up':'Nothing planned';
    const rows=next.map(x=>line(x.title,when(x),'today')),h=d.habits,f=d.finance;
    if(h&&h.total)rows.push(line('Habits',h.done+' of '+h.total+' done','habits'));
    if(f&&f.spent)rows.push(line('Spent in '+String(f.month||'').split(' ')[0],'₹'+Math.round(f.spent).toLocaleString('en-IN'),'portfolio'));
    if(!next.length)rows.push(line('Plan something','Calendar','calendar'));
    day.replaceChildren(head,...rows);
  }
  refreshDate();today();
  document.addEventListener('visibilitychange',()=>{if(!document.hidden){refreshDate();today()}});
  document.addEventListener('keydown',e=>{
    if(root.hidden || dialog.open || document.querySelector('.vc-overlay.on') || document.querySelector('#authGate:not([hidden])'))return;
    if((e.key==='/' && document.activeElement!==input) || ((e.metaKey||e.ctrlKey)&&e.key.toLowerCase()==='k')){
      e.preventDefault();e.stopImmediatePropagation();directory('search');
    }
  },true);
  root.addEventListener('click',event=>{
    const key=event.target.closest('[data-o]')?.dataset.o;
    if(!key)return;
    if(key==='close')dialog.close();
    else if(key==='roster')browse();
    else if(key==='top')root.scrollTop=0;
    else if(['search','all','menu'].includes(key))directory(key);
    else if(key==='voice') {if(preview) notice('Voice conversation');else VoiceChat.open()}
    else navigate(key);
  });
  document.getElementById('o-ask').onsubmit=e=>{
    e.preventDefault();
    if(!input.value.trim())return input.focus();
    if(preview)return notice('Conversation');
    if(chatBusy || chatInput.value.trim()) {
      open('Chat in progress');
      paragraph('You already have a draft or a reply in progress. Your new message is still on the home page.');
      panel.append(button('Open chat',()=>navigate('chat')));return;
    }
    jumpTo('chat');chatInput.value=input.value;input.value='';sendChat();
  };
  document.querySelector('.o-return')?.addEventListener('click',()=>{
    root.hidden=false;root.scrollTop=0;today();root.querySelector('.o-logo').focus();
  });
})();
