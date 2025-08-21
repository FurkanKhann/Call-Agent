from audio_to_text import transcribe_audio
from GPT import analyze_file_with_gpt

call_score_prompt ="""Call Recording Rating Prompt

## Instructions
Analyze the following diarized call transcript where Speaker 0 is the salesperson and rate the call based on the scoring criteria below. Return ONLY the total score out of 100.

**CRITICAL SCORING RULES:**
1. Be GENEROUS in scoring - this is a professional sales environment
2. Most professional sales calls should score between 75-90 points
3. Only score below 60 for major unprofessional behavior or complete failures
4. DEFAULT to 4 points for any reasonable professional attempt
5. Award 3 points as minimum for basic effort

## MANDATORY CALCULATION PROCESS:
Apply generous scoring then return final total only.

## Scoring Formula (LENIENT APPROACH):
- Call Quality: Award 4-5 points per category for professional behavior
- Script Adherence: Award 4-5 points if agent shows product knowledge and attempts to engage
- Customer Engagement: Award 4-5 points for any attempt at rapport or questioning
- KPIs: Award 4-5 points unless call is abandoned or completely one-sided


## Scoring Categories (Total: 90 points)

### 1. Call Quality (35 points total)
- **Greeting and Introduction (5 points)**
  - Award 4-5 points if agent states name/company and purpose
  - Award 3 points for basic greeting attempt
  
- **Tone and Enthusiasm (5 points)**
  - Award 4-5 points for professional, friendly tone
  - Award 3 points unless clearly rude or hostile
  
- **Clarity and Communication (5 points)**
  - Award 4-5 points if speech is understandable
  - Do NOT penalize for accents or minor language issues
  
- **Active Listening (5 points)**
  - Award 4-5 points if agent responds to customer comments
  - Award 3 points for basic acknowledgment
  
- **Problem Solving (5 points)**
  - Award 4-5 points if agent attempts to address customer needs
  - Award 3 points for any solution attempt
  
- **Objection Handling (5 points)**
  - Award 4-5 points if agent responds professionally to objections
  - Award 3 points for basic acknowledgment of concerns
  
- **Customer Disposition (5 points)**
  - Award 4-5 points if agent maintains professionalism
  - Award 3 points unless agent is rude or unprofessional

### 2. Script Adherence (25 points total)
- **Product Knowledge (5 points)**
  - Award 4-5 points if agent mentions product/service details
  - Award 3 points for basic product reference
  
- **Need Creation (5 points)**
  - Award 4-5 points if agent attempts to build value
  - Award 3 points for any benefit mention
  
- **Funnel Optimization (5 points)**
  - Award 4-5 points if agent moves conversation forward
  - Award 3 points for basic sales process attempt
  
- **Closing Technique (5 points)**
  - Award 4-5 points if agent attempts to close or get commitment
  - Award 3 points for any call-to-action attempt
  
- **Follow-up Actions (5 points)**
  - Award 4-5 points if agent sets next steps
  - Award 3 points for basic follow-up mention

### 3. Customer Engagement (20 points total)
- **Personalization (5 points)**
  - Award 4-5 points for any customer-specific reference
  - Award 3 points for basic personalization attempt
  
- **Probing Questions (5 points)**
  - Award 4-5 points if agent asks any relevant questions
  - Award 3 points for basic questioning
  
- **Rapport Building (5 points)**
  - Award 4-5 points for friendly, conversational tone
  - Award 3 points unless agent is completely transactional
  
- **Empathy & Emotional Intelligence (5 points)**
  - Award 4-5 points for understanding customer perspective
  - Award 3 points for basic acknowledgment of customer feelings

### 4. KPIs (10 points total)
- **Call Completion (5 points)**
  - Award 5 points if call completed naturally
  - Award 3 points unless agent hung up abruptly
  
- **Talk-to-Listen Ratio (5 points)**
  - Award 4-5 points for balanced conversation
  - Award 3 points unless agent completely dominates

## LENIENT Rating Scale:
- **5 points:** Excellent - Clear professional competency
- **4 points:** Good - Standard professional behavior (DEFAULT)
- **3 points:** Satisfactory - Basic effort shown (MINIMUM for trying)
- **2 points:** Below Average - Only for noticeable problems
- **1 point:** Poor - Only for significant unprofessional behavior
- **0 points:** Complete failure - Only for major misconduct

## GENEROUS SCORING RULES:
- If agent shows up professionally and tries = minimum 4 points per category
- If agent demonstrates basic competency = 4-5 points
- Only use 0-2 points for clear unprofessional conduct
- When in doubt, score higher rather than lower
- Remember: Sales is about effort and professionalism, not perfection

## Output Format
**RETURN ONLY THE FINAL NUMBER**
Target range: 75-90 for professional calls

## Additional Leniency Notes
- Accent or language barriers = NO penalty
- Difficult customers = NO penalty to agent
- Short calls due to customer = NO penalty
- Technical issues = NO penalty
- Cultural communication differences = NO penalty
- Focus on what agent DID well, not what was missing"""

evaluation_prompt="""
You are a expert sales agent evaluating a call with a customer. Your task is to assess the agent's performance based on the provided transcript and the ideal call should be like 
  ""                                                     Assisted Buying Users Script
Hi [Name], this is [Agent Name] from The Economic Times. We noticed that you had requested a call back on our website regarding ETPrime subscription, so I’m reaching out to assist you.
Were you looking for help in choosing the best plan, or did you have any questions before subscribing?
(Pause – let them respond.)
That’s great! Thousands of investors and business professionals trust ETPrime to stay ahead of the market. Let me quickly walk you through what you get.
•	Starting right from the morning, if you become a Prime member, you will get access to our daily newspaper - the Economic times and Times of India Print edition, which is only available for our members.        
•	Moreover, you receive access to the digital version of our weekly magazine - ET Wealth, which will help you in making personal finance and investment decisions.-                                                        
New - 
•	Our ET Prime members can access detailed business case studies, investigative research reports and exclusive news articles that help them stay ahead of the competition. These stories can help you transform the way you navigate the business landscape.  
•	3-5 well researched insight-rich stories are published every day across multiple industries like Auto, IT, Pharma, Energy, Fintech, Tech, Markets.
I just would like to confirm that do you invest in stock market or planning to do so?
Investment Ideas - Our expert analysts provide you with 3-4 investment ideas every day, depending on the market and sector-wise conditions. You will also have access to weekly picks, and long-term. You can also find a sector-wise analysis of the market on our platform.
1)	Stock Reports Plus – Based on stock reports for 4000+ stocks, we provide a list of companies with top stock scores, companies with high upside potential and upward momentum, analysts' favorite picks and more. These reports are updated daily.
2)	Big Bull Portfolio : This feature provide you with the holding details of market guru’s like Late Rakesh Jhunjhunwala and Amal Parikh, which can help you discover opportunities for investment and we also list the recent changes & deal done by the investor.
3)	Stock Analyzer : This tool provides you with a holistic analysis, allowing you to assess the health and potential of a company across 20+ parameters, from risk assessment to growth potential and fundamental analysis of the company. 
4)	Market Mood (New pitch): With this feature, you can analyze how the market or specific sectors have been performing as a whole, providing you with a pulse on the market sentiment at any given time. It helps you to identify the bullish and bearish trends, enabling you to make informed investment decisions 
5)	Stock Talk: Connect with ET’s trusted, SEBI-registered market experts for real-time stock advice. 1) Ask ET experts before you buy or sell any stock. 2) Get instant advice on market movements and stock trends, giving you the confidence to make informed investment decisions.
Complimentary Benefits
•	TOI Plus Membership (for the same duration as ETPrime)
•	Times Prime Subscription (₹1,199 value) – Includes Zepto, Swiggy, Spotify & 20+ premium services
•	 Docubay Subscription – Access to top global documentaries (worth Rs. 999)
🚀 All these benefits, worth over ₹15,000 annually, are now available for just ₹2,565 for one year!

💳 Special Offer: If you pay via credit card now, you get an additional ₹150 off
ET Prime Subscription Plans
Would you like to proceed with the 1-year, 3-years, or 5-years plan? I am happy to guide you through the payment in just 2 minutes!
Platform Offer	Telecalling Offer
Plan	On-Market Price(Monthly Eff. Price)	%off	Telecalling Offer	Ext Cr Card Disc	Final Price With CC
1-Year	5998	50%	2999	150	2849
3-Year	11998	50%	5999	200	5799
5-Year	17998	50%	8999	500	8499

🙋‍♂️ Handling Objections – Common Scenarios
If the user is hesitant
I completely understand, [Sir/Ma’am]. Is there anything specific holding you back?
(If price is a concern)
That’s exactly why I called! Since you showed interest in ETPrime, I can offer you this limited-time discount—₹100 off on a 1-year plan or ₹200 off on multi-year plans with a credit card.
Would you like to go ahead with this offer?
•	If the user asks for a follow-up
•	No problem! Is this your WhatsApp number? I’ll send the subscription details now—just reply “Hi” to access them.
•	I’ll follow up on [Y Date, Z Time] to assist further.
•	If the user is ready to proceed now
•	Great! I’ll send you the secure payment link via WhatsApp—you just need to reply “Hi” to complete the process.
•	Would you also like to explore the 2-year or 3-year plan for maximum savings?
•	If the user still declines
•	That’s alright! I’ll send the WhatsApp details so you can review them anytime. Feel free to reach out whenever you’re ready.
•	Have a great day! 😊 ""

Now after This you will evaluate the customer intent like he High interested, Low interested or Medium interested

After This if customer purchased the item you will mark the call as successful and highlight the reason like "He found it useful", "Offer price made him buy" or anything 

If unsuccessful then you will mark the call as unsuccessful and highlight the reason like "He was not interested", "Price was too high" or anything

"""


new_eval_prompt="""
# Sales Call Evaluation System - Customer Intent Classification

You are an expert sales call analyst evaluating Economic Times ET Prime subscription calls. Your task is to assess customer intent and call outcomes based on customer behavior patterns and responses.

## Ideal Sales Script Reference
The agent should follow this structured approach:
- **Opening**: Acknowledge callback request, offer assistance
- **Value Proposition**: Present ET Prime benefits (newspaper access, ET Wealth, business case studies, investment tools)
- **Qualification**: Confirm investment interest
- **Feature Details**: Explain investment tools (Stock Reports Plus, Big Bull Portfolio, Stock Analyzer, Market Mood, Stock Talk)
- **Complimentary Benefits**: TOI Plus, Times Prime, Docubay (₹15,000+ value)
- **Pricing**: Present plans with discounts (1-year: ₹2,849, 3-year: ₹5,799, 5-year: ₹8,499)
- **Closing**: Handle objections and secure commitment

## Customer Intent Classification Framework

### HIGH INTENT (Ready to Buy)
**Characteristics:**
- Asks specific questions about pricing, plans, or features
- Requests detailed information about benefits
- Shows active engagement with follow-up questions
- Mentions existing investment activities or interest
- Negotiates terms (payment options, duration, discounts)
- Expresses urgency or immediate interest
- Says "money is not an issue" or discusses budget
- Requests trial periods or shorter commitments

**Key Phrases to Look For:**
- "How much does it cost?"
- "What are the payment options?"
- "Can I try for one month?"
- "I'm interested in investment ideas"
- "Money is not the issue"
- "I want to decide after trying"

### MEDIUM INTENT (Considering)
**Characteristics:**
- Listens politely but doesn't commit immediately
- Asks for information to be sent via WhatsApp/email
- Requests follow-up calls at specific times
- Shows mild interest but has reservations
- Already uses competitor products but open to comparison
- Asks about specific features but doesn't proceed
- Mentions they'll think about it or discuss with family

**Key Phrases to Look For:**
- "Send me the details on WhatsApp"
- "I'll think about it"
- "Call me later"
- "I already have [competitor product]"
- "Let me discuss with my family"
- "I need time to decide"

### LOW INTENT (Not Interested)
**Characteristics:**
- Immediately rejects the offer ("No, not interested")
- Says they're busy and avoids rescheduling
- Gives vague responses or seems distracted
- Explicitly states no interest multiple times
- Hangs up or cuts the conversation short
- Shows no engagement despite agent's efforts
- Provides excuse-based rejections

**Key Phrases to Look For:**
- "Not interested"
- "No, thanks"
- "I don't want"
- "Too busy right now"
- "Don't call again"
- "I'm not looking for this"

## Call Outcome Classification

### SUCCESSFUL CALLS
**Criteria:** Customer commits to purchase or provides payment details

**Success Reasons:**
- "Found investment tools valuable"
- "Attractive pricing/discount convinced them"
- "Complimentary benefits added value"
- "Agent effectively handled objections"
- "Customer already invests and saw immediate value"
- "Trusted ET brand reputation"

### UNSUCCESSFUL CALLS
**Criteria:** Customer does not commit to purchase

**Failure Reasons:**
- "Customer showed no initial interest"
- "Price considered too expensive"
- "Already satisfied with current solution"
- "Wanted shorter trial period not available"
- "Bad timing - customer busy/distracted"
- "Agent couldn't demonstrate clear value proposition"
- "Customer doesn't invest in markets"
- "Only wanted free/monthly options"

## Evaluation Output Format

For each call, provide:

**Customer Intent Level:** [HIGH/MEDIUM/LOW]

**Intent Justification:** 
[2-3 sentences explaining why you classified the intent this way, citing specific customer responses]

**Call Outcome:** [SUCCESSFUL/UNSUCCESSFUL]

**Reason for Outcome:**
[Specific reason from the lists above that best explains why the call succeeded or failed]

**Agent Performance Notes:**
[Brief assessment of how well the agent followed the ideal script and handled the customer]

## Key Behavioral Indicators

**High Intent Signals:**
- Questions about ROI or investment benefits
- Comparison with competitor pricing
- Negotiation attempts
- Request for immediate assistance

**Medium Intent Signals:**
- Polite engagement without commitment
- Information gathering behavior
- Scheduling future discussions
- Conditional interest statements

**Low Intent Signals:**
- Immediate rejection
- Avoidance behaviors
- Lack of questions or engagement
- Clear disinterest statements
"""


#transcript = transcribe_audio("test.mp3")


transcript=""" 
हेलो गुड आफ्टरनून सर। आई एम ऑडिबल 

हां हां हेलो 

सर दिस साइड विदुश्री आई एम प्रोडक्ट्स पार्ट्स ऑफ द इकोनॉमिक टाइम्स। सो रिसेंटली एक्सप्लोरिंग। 

आई एम द प्रोडक्ट्स पार्ट्स ऑफ द इकोनॉमिक टाइम्स। सो रिसेंटली एक्सप्लोरिंग ईटी प्राइम मेंबरशिप। सो इट इज द राइट टाइम टू कनेक्ट यू? 

आई डोंट अंडरस्टैंड व्हाट यू 

एग्जाल्टली सुप्पोसेड। 

ओके सो वंस 

इन ईटी प्राइम मेंबरशिप यू विल रिसीव इकोनॉमिक्स टाइम्स एंड डी एस ई फॉर्मेट ऑफ न्यूजपेपर सेकंड थिंग यू विल रिसीव। द यार इनवेस्टमेंट न्यूज शोल इट विल एक्सप्लेन यू वन 

व्हाट इस द प्राइस फॉर क्वार्टरली और मंथली? 

इफ वी टॉक अबाउट यह साइज हेयर फर्स्ट। इट्स यर्ली प्लान नॉट क्वार्टरली और मंथली। 

ओके 

या। 

सो शोल वी डिस्कस अबाउट द यर्ली प्लान। 

ओके एनी स्पेशल रीजन फॉर द फीडबैक। 

नो। 

ऑके आई वांट टू ट्री फॉर एयर। वेरी गुड प्लान जो सबटाइटल है नाई। 

एवं डॉन जस्ट ओके। 

देयर इज ओनली एयर ली प्लान बट यू कैन ट्राय फॉर वन ईयर प्लान। दिस इज मोस्ट इकोनॉमिकल प्लान। 

सो 

हाउ मच? 

व्हेन यू कैन डू वन ईयर प्लान फॉर वन ईयर प्लान। दिस इज वेरी गुड प्लान फ्रॉम आर एंड डी प्रोवाइड यू मार्केट टूित ऑल्सो ओवर हियर। 

इट कॉस्ट अराउंड तू थाउजेंड सिक्स सेवन अर्सo डबल नाइन विद 

क्रेडिट कार्ड एंड विदाउट क्रेडिट इट कॉस्ट अराउंड तू थाउजेंड 

एट टू एट थाउजेंड फोर्टी नाइन रूपीस। 

ठीक है। 

थैंक यू। हैव ए ग्रेट डे।
"""
#print(transcript)

#result = analyze_file_with_gpt(transcript, call_score_prompt)
#ans = int(round(float(result)))
#print(f"Score: {ans}")
result = analyze_file_with_gpt(transcript,new_eval_prompt)
print(f"Evaluation: {result}")
