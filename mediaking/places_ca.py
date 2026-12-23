"""Chinese names for Canadian places, and the other ways people type them.

``geodata/places_ca.bin`` holds English / French names. Provinces and the places Chinese speakers
have an established name for are shown in simplified Chinese; everything else keeps its own name.
The first name is shown, the others are only understood when searching.
"""
from __future__ import annotations

import re
import unicodedata

PROVINCES = {
    "Alberta": ("阿尔伯塔省", "艾伯塔省", "亚伯达省", "阿省"),
    "British Columbia": ("不列颠哥伦比亚省", "卑诗省", "BC省", "BC"),
    "Manitoba": ("曼尼托巴省", "缅省"),
    "New Brunswick": ("新不伦瑞克省", "纽宾士域省", "NB省"),
    "Newfoundland and Labrador": ("纽芬兰与拉布拉多省", "纽芬兰省", "纽芬兰", "Newfoundland", "Labrador"),
    "Nova Scotia": ("新斯科舍省", "诺华斯高沙省", "NS省"),
    "Northwest Territories": ("西北地区", "NWT"),
    "Nunavut": ("努纳武特地区", "努纳武特"),
    "Ontario": ("安大略省", "安省"),
    "Prince Edward Island": ("爱德华王子岛省", "爱德华王子岛", "PEI"),
    "Quebec": ("魁北克省", "魁省", "Québec"),
    "Saskatchewan": ("萨斯喀彻温省", "萨省"),
    "Yukon": ("育空地区", "育空"),
}

# (province, name in the data): (shown name, other names...)
CITIES = {
    ("Ontario", "Toronto"): ("多伦多",), ("Ontario", "Ottawa"): ("渥太华",),
    ("Ontario", "Mississauga"): ("密西沙加", "米西索加", "密西西加"), ("Ontario", "Brampton"): ("布兰普顿", "宾顿"),
    ("Ontario", "Markham"): ("万锦", "马卡姆"), ("Ontario", "Richmond Hill"): ("列治文山", "里士满希尔"),
    ("Ontario", "Vaughan"): ("旺市", "沃恩"), ("Ontario", "Oakville"): ("奥克维尔", "奥克维"),
    ("Ontario", "Burlington"): ("伯灵顿",), ("Ontario", "Milton"): ("米尔顿",),
    ("Ontario", "Hamilton"): ("哈密尔顿", "汉密尔顿"), ("Ontario", "London"): ("伦敦",),
    ("Ontario", "Kitchener"): ("基奇纳",), ("Ontario", "Waterloo"): ("滑铁卢",), ("Ontario", "Cambridge"): ("剑桥",),
    ("Ontario", "Guelph"): ("圭尔夫", "贵湖"), ("Ontario", "Windsor"): ("温莎",), ("Ontario", "Kingston"): ("金斯顿", "京士顿"),
    ("Ontario", "Niagara Falls"): ("尼亚加拉瀑布城", "尼亚加拉大瀑布", "尼亚加拉瀑布"),
    ("Ontario", "Niagara-on-the-Lake"): ("滨湖尼亚加拉", "尼亚加拉湖滨小镇"),
    ("Ontario", "St. Catharines"): ("圣凯瑟琳斯",), ("Ontario", "Barrie"): ("巴里",), ("Ontario", "Oshawa"): ("奥沙瓦",),
    ("Ontario", "Whitby"): ("惠特比",), ("Ontario", "Ajax"): ("阿贾克斯",), ("Ontario", "Pickering"): ("皮克灵",),
    ("Ontario", "Aurora"): ("奥罗拉",), ("Ontario", "Newmarket"): ("纽马克特",),
    ("Ontario", "Greater Sudbury"): ("大萨德伯里", "萨德伯里", "Sudbury"), ("Ontario", "Thunder Bay"): ("桑德贝", "雷湾"),
    ("Ontario", "Sarnia"): ("萨尼亚",), ("Ontario", "Stratford"): ("斯特拉特福",), ("Ontario", "St. Thomas"): ("圣托马斯",),
    ("Ontario", "Peterborough"): ("彼得伯勒",), ("Ontario", "Brantford"): ("布兰特福德",),
    ("Ontario", "Woodstock"): ("伍德斯托克",), ("Ontario", "Chatham-Kent"): ("查塔姆-肯特", "Chatham"),
    ("Quebec", "Montréal"): ("蒙特利尔", "满地可"), ("Quebec", "Québec"): ("魁北克市", "魁北克城", "Quebec City"),
    ("Quebec", "Laval"): ("拉瓦尔",), ("Quebec", "Gatineau"): ("加蒂诺",), ("Quebec", "Longueuil"): ("隆格伊",),
    ("Quebec", "Sherbrooke"): ("舍布鲁克",), ("Quebec", "Trois-Rivières"): ("三河市",), ("Quebec", "Brossard"): ("布罗萨尔",),
    ("Quebec", "Mont-Tremblant"): ("蒙特朗布朗", "翠湖山庄"),
    ("British Columbia", "Vancouver"): ("温哥华",), ("British Columbia", "Richmond"): ("列治文", "里士满"),
    ("British Columbia", "Burnaby"): ("本拿比", "伯纳比"), ("British Columbia", "Surrey"): ("素里",),
    ("British Columbia", "Coquitlam"): ("高贵林",), ("British Columbia", "Port Coquitlam"): ("高贵林港",),
    ("British Columbia", "Port Moody"): ("满地宝",), ("British Columbia", "New Westminster"): ("新威斯敏斯特", "新西敏"),
    ("British Columbia", "North Vancouver"): ("北温哥华",), ("British Columbia", "West Vancouver"): ("西温哥华",),
    ("British Columbia", "Delta"): ("三角洲市",), ("British Columbia", "Langley"): ("兰里",),
    ("British Columbia", "Victoria"): ("维多利亚",), ("British Columbia", "Whistler"): ("惠斯勒", "威士拿"),
    ("British Columbia", "Kelowna"): ("基洛纳",), ("British Columbia", "Kamloops"): ("甘露市", "坎卢普斯"),
    ("British Columbia", "Nanaimo"): ("纳奈莫",), ("British Columbia", "Squamish"): ("斯阔米什",),
    ("Alberta", "Calgary"): ("卡尔加里", "卡加利"), ("Alberta", "Edmonton"): ("埃德蒙顿", "爱民顿"),
    ("Alberta", "Banff"): ("班夫",), ("Alberta", "Jasper"): ("贾斯珀",), ("Alberta", "Canmore"): ("坎莫尔",),
    ("Alberta", "Red Deer"): ("红鹿市",), ("Alberta", "Lethbridge"): ("莱斯布里奇",),
    ("Alberta", "Improvement District No. 9"): ("班夫国家公园", "Banff National Park"),
    ("Alberta", "Improvement District No. 12"): ("贾斯珀国家公园", "Jasper National Park"),
    ("Manitoba", "Winnipeg"): ("温尼伯",), ("Manitoba", "Churchill"): ("丘吉尔",),
    ("Saskatchewan", "Regina"): ("里贾纳",), ("Saskatchewan", "Saskatoon"): ("萨斯卡通",),
    ("Nova Scotia", "Halifax"): ("哈利法克斯",), ("Nova Scotia", "Lunenburg"): ("卢嫩堡",),
    ("New Brunswick", "Fredericton"): ("弗雷德里克顿",), ("New Brunswick", "Moncton"): ("蒙克顿",),
    ("New Brunswick", "Saint John"): ("圣约翰",),
    ("Prince Edward Island", "Charlottetown"): ("夏洛特敦", "夏洛特顿"),
    ("Newfoundland and Labrador", "St. John's"): ("圣约翰斯",),
    ("Yukon", "Whitehorse"): ("怀特霍斯", "白马市"), ("Northwest Territories", "Yellowknife"): ("耶洛奈夫", "黄刀镇"),
    ("Nunavut", "Iqaluit"): ("伊卡卢伊特",),
}
DISTRICTS = {
    ("Ontario", "Peel Region"): ("皮尔地区",), ("Ontario", "York Region"): ("约克地区",),
    ("Ontario", "Halton Region"): ("霍尔顿地区",), ("Ontario", "Durham Region"): ("杜兰地区",),
    ("Ontario", "Niagara Region"): ("尼亚加拉地区",), ("Ontario", "Region of Waterloo"): ("滑铁卢地区", "Waterloo Region"),
    ("Ontario", "Muskoka District"): ("马斯科卡地区", "马斯科卡", "Muskoka"),
    ("British Columbia", "Metro Vancouver Regional District"): ("大温哥华地区", "大温", "Metro Vancouver"),
}
PARTS = {
    ("Ontario", "Etobicoke"): ("怡陶碧谷",), ("Ontario", "Scarborough"): ("士嘉堡",),
    ("Ontario", "North York"): ("北约克",), ("Ontario", "East York"): ("东约克",),
}
TABLES = {"city": CITIES, "district": DISTRICTS, "township": PARTS}

# Places whose bare name is something else in most searches ("golden retriever", 「大巴里」).
WORDS = {"hope", "golden", "field", "trail", "mission", "grand", "delta", "champion", "success", "eagle", "castle",
         "climax", "downtown", "uptown", "midtown", "centre", "center", "beach", "park", "village", "airport", "university",
         "harbour", "harbourfront", "chinatown", "lakeview", "riverside", "hillside", "lake", "river", "island", "islands", "巴里"}


def fold(name: str) -> str:
    """Montréal -> Montreal"""
    return "".join(c for c in unicodedata.normalize("NFKD", name) if not unicodedata.combining(c)).replace("’", "'")


def shown(field: str, name: str | None, province: str) -> str | None:
    if not name:
        return None
    if field == "province":
        return PROVINCES[name][0]
    return TABLES[field].get((province, name), (name,))[0]


def _reverse() -> dict[tuple[str, str], set[str]]:
    out: dict[tuple[str, str], set[str]] = {}
    for name, names in PROVINCES.items():
        out["province", names[0]] = {name, *names[1:]}
    for field, table in TABLES.items():
        for (_, name), names in table.items():
            out.setdefault((field, names[0]), set()).update((name, *names[1:]))
    return out


_OTHER = _reverse()


def aliases(field: str, name: str) -> set[str] | None:
    """Other ways to type a stored Canadian name; ``None`` when it is not one of ours."""
    known = _OTHER.get((field, name))
    if known is None and re.search(r"[\u3400-\u9fff]", name):
        return None
    names = {name, *(known or ())}
    if field == "province":
        names |= {re.sub(r"(省|地区)$", "", n) for n in names if n != "西北地区"}
    elif field == "city":
        names |= {n + "市" for n in names if re.fullmatch(r"[\u3400-\u9fff]+(?<![市园])", n)}
    elif field == "district":
        for n in tuple(names):          # Halton Region -> Halton
            stem = re.sub(r"^Region(?:al District)? of | (?:Region|County|District|Regional District)$", "", n)
            if len(stem) >= 5:
                names.add(stem)
    names |= {fold(n) for n in names}
    if field == "village" and " " not in name and "-" not in name:
        return set()                    # one word is too easily something else than a neighbourhood
    return {n for n in names if n.lower() not in WORDS and len(n) >= 2}
