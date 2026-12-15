"""Which words and which further answers should enter a view?"""

from .layout import BOLD, DARK, LINE, MIST, MONO, RUST, RUSTL, SER, TEAL, WHITE, L, R, U


def lab(b):
    y=b.section(
        "quotationLab",
        "N   /   Expanding a quotation      01",
        "Try a sentence of your own",
        "Open Vectorai-Quotations.html in a browser. A trained model reads one sentence about a subject and prepares 25 possible questions. The vocabulary and network run offline.",
        0,
    )
    b.box(L,y,U,81,MIST)
    b.label(L+14,y+19,"AN INVENTED CREDIT",8.6,MONO,TEAL)
    b.label(L+14,y+44,"The Amber Gate was directed by Peter Green.",13.8,SER,DARK,limit=U-30)
    b.label(L+14,y+66,"The Amber Gate was not directed by Peter Green.",13.8,SER,RUST,limit=U-30)
    y=b.heading(y+111,"A useful failure to reproduce")
    y=b.par(
        y,
        "Choose the director credit, then the negated credit. Both can yield Peter Green. The words are present and the quotation points to the right part of the sentence. Yet copying the name as the director in the second case makes a false claim.",
    )
    y=b.two(
        y+14,
        ("Change the question","Open the other properties. Each has a separate channel of boundary scores from the same reading. The model can also invent a different relationship for that same name."),
        ("Change what fits","Use the example with two directors and lower the price of an extra quotation. The reader can now show several pieces. Look at the actual sentence before accepting the list."),
    )
    y=b.heading(y+10,"Change the numerical solver")
    y=b.par(
        y,
        "Four learned layers predict attraction rates and targets. Compare one implicit step per token with 4,096 steps or with the analytic solution. This action runs the writer again. It changes how we approximate the equation. It supplies no new evidence.",
    )
    y=b.callout(
        y+10, "What we verified",
        "The browser and Python agreed on all 6,100 role decisions on 244 constructed inputs at both the calibrated cutoff and zero. The largest observed discrepancy in the raw endpoint scores was below 0.000008. This checks implementation fidelity.",
    )
    b.stop(y)
    b.foot("evidence/QUOTATIONS.md   /   output/Vectorai-Quotations.html   /   quotation_checks.json")


def events(b):
    y=b.section(
        "quoteEvents",
        "N   /   Expanding a quotation      02",
        "How a word can disappear",
        "An expanding answer can keep every previously selected boundary and still lose the word that changes the meaning. Here is a constructed three-word test.",
        0,
    )
    y=b.heading(y,"One set of scores, two different optimal answers")
    left=L+127
    width=75
    b.label(L,y+9,"Token",8.6,MONO,DARK)
    for k,word in enumerate(("Mia","not","Jo")):
        b.label(left+width*(k+.5),y+9,word,12,BOLD,DARK,"center")
    for j,(label,row) in enumerate((("Open",(5,-20,1)),("Close",(1,-20,5)))):
        b.label(L,y+29+18*j,label,9.6)
        for k,value in enumerate(row):
            b.label(left+width*(k+.5),y+29+18*j,value,10,MONO,DARK,"center")
    b.line(L,y+57,R,y+57,LINE)
    for j,(label,desc) in enumerate((("Price 4","Score 6"),("Price 0","Score 12"),("Protected view","Context retained"))):
        a=y+65+34*j
        b.label(L,a+16,label,9.8,BOLD,DARK)
        for k,word in enumerate(("Mia","not","Jo")):
            x=left+k*width
            if (j,k)==(1,1):
                b.label(x+width/2,a+16,"gap",9.6,MONO,RUST,"center")
                continue
            context=(j,k)==(2,1)
            b.box(x+.6,a,width-1.2,24,RUSTL if context else DARK)
            b.label(x+width/2,a+16,word,11,BOLD,RUST if context else WHITE,"center")
        b.label(R,a+16,desc,9.6,MONO,RUST if j==2 else TEAL,"right",limit=R-left-3*width-6)
    y=b.par(
        y+182,
        "Each quote earns its opening and closing values minus its price. At four, taking both outside words separately scores only four. At zero, that split earns twelve while one long quote earns ten. The outside boundaries never moved.",
    )
    y=b.heading(y+13,"An exact result for all prices")
    y=b.par(
        y,
        "One stack assigns a critical price to each possible opening and closing in linear time. Keep every event above the current price. Neighboring events can be paired and removed because an optimal path either takes both or neither under the proved inequalities.",
    )
    y=b.par(
        y+7,
        "A second stack records the first price at which each word becomes visible. This gives the smallest expanding display that contains every quote so far. Older text stays visible as context, even when the answer now ignores it.",
    )
    y=b.note(
        y+10,
        "The threshold theorem uses disjoint ordered intervals, a uniform quotation price and a specific order for breaking ties. The method is related to work on maximum-scoring disjoint segments. We make no priority claim.",
    )
    b.stop(y)
    b.foot("THEORY.md   /   Sections 379 to 384   /   src/rates.py   /   tests/test_rates_view.py")


def prices(b):
    y=b.section(
        "quotePrice",
        "N   /   Expanding a quotation      03",
        "The price of a second name",
        "Which questions need several answers? The same learned scores can support several rules. On the ten folds with unfamiliar properties, a misleading improvement becomes visible once we count the complete lists.",
        0,
    )
    y=b.heading(y,"A change in the answer rule, without retraining")
    y=b.table(y,[U-260,62,70,62,66],[
        ["Answer rule","F1","Correct","Lists","Refusal"],
        ["Old, no extra charge","66.06","40,673","241","80.65%"],
        ["Best single quotation","66.69","41,062","56","80.65%"],
        ["Same fee for every quote","64.71","38,492","414","83.96%"],
        ["Separate extra charge","66.67","41,050","57","80.65%"],
    ],emph=(4,),height=25)
    y=b.note(
        y+14,
        "Correct counts full matches on 60,000 positive occurrences. Lists counts matches on 1,434 with several values. The last column is correct refusal on 60,000 negatives. F1 is the mean of the ten fold grades.",
    )
    y=b.par(
        y+10,
        "The new separate charge gained 0.61 F1 points [0.35, 0.87] over the old rule. Yet it effectively chose one answer in nine of ten folds. It fixed 561 more single-value cases on net and lost 184 lists. A user asking for all the names might reasonably reject this trade.",
    )
    y=b.heading(y+12,"What changed between levels?")
    y=b.two(
        y,
        ("Across all possible prices","Among 4,418,932 token positions, 457,947 disappeared at least once. This includes extreme negative prices that reward splitting every phrase."),
        ("Across nine fixed prices","At least one token disappeared on 7,906 of 120,000 requests. We saw 23,184 affected positions. The protected view retains them as context."),
    )
    y=b.callout(
        y+9,
        "An exact computation is possible",
        "The compiled calculation matched the direct recurrence on 1,313,900 request and price combinations. This includes a separate fixed-property study. It establishes agreement with a chosen numerical objective, which can still drop a necessary name.",
    )
    b.stop(y)
    b.foot("evidence/RATES.md   /   rates_grade.csv   /   rates_effects.csv   /   rates_paths.csv")


def plural(b):
    y=b.section(
        "manyAnswers",
        "N   /   Expanding a quotation      04",
        "Where did the names go?",
        "For each accepted request, build a menu of possible replies from the original reader’s scores. We tried to recognize questions that needed more than one answer, without calling the original model again.",
        0,
    )
    y=b.heading(y,"1,434 questions with several reference values")
    parts=[(243,"Refused",RUST),(325,"No match",DARK),(761,"Missed in menu",TEAL),(105,"Found",MIST)]
    start=L
    for n,label,color in parts:
        w=U*n/1434
        b.box(start,y-6,w-1,24,color)
        b.label(start+w/2,y+10,f"{n:,}",10,BOLD,DARK if color==MIST else WHITE,"center")
        start+=w
    y=b.note(y+39,"From left to right, 243 were refused. On 325 the options were all wrong. On 761 the answer was available but passed over. The main selector chose a correct reply on 105.")
    y=b.par(
        y+8,
        "An experiment with privileged information explains the size of the gap. If told the true number of values, simply choosing the nearest number of quotations would have recovered 829 of the 866 achievable lists. The reader has to infer this number.",
    )
    y=b.heading(y+12,"What if the user cares more about getting the whole list?")
    y=b.table(y,[U-190,58,56,76],[
        ["Selector","F1","Lists","Wrong sets"],
        ["Numbers alone","66.47","88","869"],
        ["Also read punctuation and wording","66.55","105","1,302"],
        ["Separate predictions, weight 2","66.46","165","1,782"],
        ["Separate predictions, weight 4","66.24","244","2,337"],
        ["Separate predictions, weight 8","65.81","328","3,168"],
    ],emph=(4,),height=24,pt=9.4)
    y=b.note(y+14,"Wrong sets counts incorrect replies that used several spans, on all 120,000 occurrences. Lists counts matches under the benchmark rule, which ignores order. These experiments used previously examined folds.")
    y=b.callout(
        y+12,
        "A gain with a measurable price",
        "Weight four added 139 correct lists over the main model, a 9.69 point gain [5.60, 14.16]. It lost 336 other correct replies on net. We need a way to ask for a complete list without treating every second name as an answer.",
        warm=True,
    )
    b.stop(y)
    b.foot("evidence/PLURAL.md   /   plural_choices.csv   /   plural_grade.csv   /   plural_effects.csv")
