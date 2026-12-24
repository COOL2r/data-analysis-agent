"""生成示例电商订单数据 data/orders.csv（固定随机种子，可复现）。"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

REGIONS = ["华东", "华北", "华南", "西南", "华中"]
REGION_P = [0.32, 0.22, 0.24, 0.12, 0.10]
CHANNELS = ["App", "小程序", "网页", "线下门店"]
CHANNEL_P = [0.40, 0.25, 0.20, 0.15]
CATALOG = {
    "手机": (["A1", "A2", "A3"], 4500),
    "电脑": (["B1", "B2"], 6200),
    "家电": (["C1", "C2", "C3"], 1800),
    "服饰": (["D1", "D2", "D3", "D4"], 260),
    "食品": (["E1", "E2"], 45),
}
CATEGORY_P = [0.20, 0.12, 0.20, 0.28, 0.20]


def main() -> None:
    rng = np.random.default_rng(42)
    n = 600
    start = np.datetime64("2025-01-01")
    end = np.datetime64("2025-12-31")

    rows = []
    for i in range(n):
        region = rng.choice(REGIONS, p=REGION_P)
        channel = rng.choice(CHANNELS, p=CHANNEL_P)
        category = rng.choice(list(CATALOG), p=CATEGORY_P)
        products, base_price = CATALOG[category]
        product = rng.choice(products)
        quantity = int(rng.integers(1, 6))
        unit_price = round(float(base_price) * float(rng.uniform(0.8, 1.2)), 2)
        order_date = start + np.timedelta64(int(rng.integers(0, 365)), "D")
        rows.append(
            {
                "order_id": f"O{10000 + i}",
                "order_date": str(order_date),
                "region": region,
                "channel": channel,
                "category": category,
                "product": product,
                "quantity": quantity,
                "unit_price": unit_price,
                "revenue": round(quantity * unit_price, 2),
                "customer_id": f"C{int(rng.integers(1, 261)):04d}",
                "rating": int(rng.integers(1, 6)) if rng.random() > 0.08 else np.nan,
                "is_refund": int(rng.random() < 0.05),
            }
        )

    df = pd.DataFrame(rows)
    out_dir = Path(__file__).resolve().parent
    out = out_dir / "orders.csv"
    df.to_csv(out, index=False, encoding="utf-8-sig")
    print(f"已生成 {out}：{len(df)} 行 × {df.shape[1]} 列")

    for name, table in make_related_tables().items():
        path = out_dir / f"{name}.csv"
        table.to_csv(path, index=False, encoding="utf-8-sig")
        print(f"已生成 {path}：{len(table)} 行 × {table.shape[1]} 列")


SURNAMES = list("王李张刘陈杨黄赵吴周徐孙马朱胡郭何高林罗")
GIVEN_NAMES = list("伟芳娜敏静丽强磊军洋勇艳杰涛明超秀霞平刚桂英")
CITIES = ["上海", "北京", "广州", "深圳", "杭州", "成都", "武汉", "南京", "西安", "重庆"]
MEMBER_LEVELS = ["普通", "银卡", "金卡"]
PRODUCT_INFO = {
    "A1": ("星耀手机 A1", "星河"),
    "A2": ("星耀手机 A2", "星河"),
    "A3": ("极光手机 A3", "极光"),
    "B1": ("云帆笔记本 B1", "云帆"),
    "B2": ("云帆笔记本 B2", "云帆"),
    "C1": ("蓝鲸冰箱 C1", "蓝鲸"),
    "C2": ("蓝鲸洗衣机 C2", "蓝鲸"),
    "C3": ("松风空调 C3", "松风"),
    "D1": ("简衣T恤 D1", "简衣"),
    "D2": ("简衣牛仔裤 D2", "简衣"),
    "D3": ("简衣羽绒服 D3", "简衣"),
    "D4": ("简衣卫衣 D4", "简衣"),
    "E1": ("鲜记坚果 E1", "鲜记"),
    "E2": ("鲜记饼干 E2", "鲜记"),
}
REGION_INFO = [
    ("华东", "王海", "上海"),
    ("华北", "李静", "北京"),
    ("华南", "陈锋", "广州"),
    ("华中", "周敏", "武汉"),
    ("西南", "赵磊", "成都"),
]


def make_related_tables() -> dict[str, pd.DataFrame]:
    """与 orders.csv 关联的三张维表（各自独立随机种子，不影响 orders 的生成序列）。"""
    rng = np.random.default_rng(43)
    customers = []
    for i in range(1, 261):
        given = rng.choice(GIVEN_NAMES) + (rng.choice(GIVEN_NAMES) if rng.random() < 0.5 else "")
        customers.append(
            {
                "customer_id": f"C{i:04d}",
                "name": rng.choice(SURNAMES) + given,
                "gender": rng.choice(["男", "女"], p=[0.48, 0.52]),
                "age": int(rng.integers(18, 61)),
                "city": rng.choice(CITIES),
                "register_date": str(np.datetime64("2023-01-01") + np.timedelta64(int(rng.integers(0, 900)), "D")),
                "member_level": rng.choice(MEMBER_LEVELS, p=[0.6, 0.28, 0.12]),
            }
        )

    rng2 = np.random.default_rng(44)
    products = []
    for category, (codes, base_price) in CATALOG.items():
        for code in codes:
            product_name, brand = PRODUCT_INFO[code]
            products.append(
                {
                    "product": code,
                    "product_name": product_name,
                    "category": category,
                    "brand": brand,
                    "cost_price": round(float(base_price) * float(rng2.uniform(0.55, 0.8)), 2),
                }
            )

    regions = pd.DataFrame(REGION_INFO, columns=["region", "manager", "warehouse_city"])
    return {
        "customers": pd.DataFrame(customers),
        "products": pd.DataFrame(products),
        "regions": regions,
    }


if __name__ == "__main__":
    main()
