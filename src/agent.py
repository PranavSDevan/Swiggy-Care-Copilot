import json,re
from src import tools
from src.memory import Memory
from src.text import classify_ticket
from src.llm import build_prompt,mock_llm,evidence

def run_agent(message,session):
    trace=[]
    raw=message if isinstance(message,str) else ''
    ids=re.findall(r'\b(?!orders?\b)ord[\w-]*',raw,re.I)
    category,confidence=classify_ticket(raw) if raw.strip() else (None,0)
    state=dict(text=raw,order_id=ids[0] if ids else None,category=category,confidence=confidence)
    view=session.history_for_prompt()
    recalled=session.recall(raw)
    facts=session.facts.copy()
    history=dict(facts=facts,buffer=view,recalled=recalled)
    def finish(answer,valid=None):
        session.remember(raw,answer,valid)
        return dict(answer=answer,trace=trace,perception=state,recalled=recalled,tokens=sum(len(a['text'].split()) for a in view),dropped=len(view)<len(session.buffer)-2)

    def call(fn,reason,**args):
        result=fn(**args)
        trace.append(dict(thought=reason,action=fn.__name__,action_input=args,observation=result))
        return result

    if not raw.strip():
        return finish('Please enter a message so I can help.')
    if any(not re.fullmatch(r'ORD[0-9]{6}',i) for i in ids):
        return finish('Please check the order ID. Use ORD followed by exactly six digits.')
    s=raw.lower()
    late=bool(re.search(r'\b(late|lateness|delayed|delay|compensat\w*|wait\w*|credit|overdue)\b',s))
    oid=state['order_id'] or (facts.get('order_id',None) if late else None)
    earlier='earlier' in s or 'previously' in s
    personal=any(w in s for w in ['my name?','what is my name','which order','my city','where am i from'])
    greeting=bool(re.search(r'\b(i am|my name is)\s+\w+',s)) and '?' not in raw
    policy=bool(re.search(r'\b(refund|cancel\w*|payment|policy|promo|coupon\w*|membership|cash|fee|account|app|number|missing|quality|gold|upi)\b',s))
    policy=policy or ('?' in s and not late and category!='late_delivery')
    chunks=[]
    if oid:
        details=call(tools.get_order_details,'Verify this order before applying any rule.',order_id=oid)
        if 'error' in details:
            return finish('Sorry, I could not find that order. Please check the ID.')
        credit=call(tools.check_delay_compensation,'Apply both inclusive P01 thresholds.',order_id=oid)
        call(tools.predict_refund_risk,'Screen for human review.',order_id=oid)
        delay=credit['delay_min']
        timing=f'a delay of {delay} minutes' if delay>=0 else f'an arrival {-delay} minutes early'
        chunks.append(dict(id='P01',text=f"Order {oid} had {timing}. The wallet credit is INR {credit['amount_inr']}."))
    if earlier and recalled:
        r=recalled[0]
        chunks.insert(0,dict(id='MEMORY',text=f"On turn {r['turn']} you asked “{r['text']}”"))
    elif personal or (greeting and not oid):
        text=f"Your name is {facts.get('name','unknown')}. Your city is {facts.get('city','unknown')}. Your last verified order is {facts.get('order_id','unknown')}."
        if greeting and not personal:
            text='Thank you for introducing yourself. How can I help with your order?'
        chunks.insert(0,dict(id='MEMORY',text=text))
    elif not oid or policy:
        results=call(tools.search_policy,f'Find handbook evidence for the {category} queue.',query=raw)['results']
        relevant=evidence(results)
        if late and oid:
            chunks.extend(relevant)
        else:
            chunks=relevant+chunks
    if not chunks:
        history['tool_results']=trace
    if chunks:
        chunks.extend(dict(id='MEMORY',text=json.dumps(t['observation'])) for t in trace)
    answer=mock_llm(build_prompt(raw,chunks,history))
    return finish(answer,state['order_id'])
TURNS=['Hi, I am Aarav from Pune.', 'My order ORD000266 was very late.', 'Will I get any compensation for it?', 'Also what is the refund timeline for UPI?', 'Can I use two promo codes next time?', 'How do I change my registered mobile number?', 'Do Gold members get free delivery?', 'The app freezes on the cart page.', 'What is the cancellation fee after the restaurant accepts?', 'Is Cash on Delivery allowed for a 2500 rupee order?', 'Remind me which order I complained about and what is my name?', 'What did I ask earlier about changing my number?']
CASES=['ORD000266 was delivered so late, what do I get?', 'Order ORD000047 arrived late', 'ORD000009 reached after a long wait', 'ORD000001 was a bit late', 'ORD000002 was fine, just checking the status', 'ORD999999 never reached me', 'Where is ORD00026?', 'How long does a card refund take?']
