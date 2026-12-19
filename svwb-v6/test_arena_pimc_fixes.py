# -*- coding: utf-8 -*-
"""针对 arena_pimc.py / arena_bot.py / live.rs 修复的单元测试（覆盖全部 11 项核心场景）。"""
from __future__ import annotations

import http.client
import json
import sys
import unittest
from pathlib import Path
from unittest import mock

import torch

V6 = Path(__file__).resolve().parent
if str(V6) not in sys.path:
    sys.path.insert(0, str(V6))

import swb_core
import arena_bot as ab
import arena_pimc as ap

MODEL_PATH = V6 / "models" / "v8_long_6h.pt"
if not MODEL_PATH.exists():
    MODEL_PATH = V6 / "models" / "v7_s3c_rnad_clean_20m.pt"


def _make_player(
    *,
    is_second: bool = False,
    life: int = 20,
    max_life: int = 20,
    pp: int = 3,
    max_pp: int = 3,
    turn_count: int = 3,
    ep: int = 0,
    sep: int = 0,
    evolved_this_turn: bool = False,
    rally: int = 0,
    hand: list | None = None,
    board: list | None = None,
    deck: list | None = None,
    initial_deck: list | None = None,
    destroyed: list | None = None,
    public_spent: list | None = None,
    crests: list | None = None,
    artifact_kinds: list | None = None,
    extra_early_used: bool = False,
    extra_late_used: bool = False,
    extra_used_turn: bool = False,
    extra_spent_turn: bool = False,
    class_fallback_card: int = 10061130,
) -> dict:
    init = initial_deck if initial_deck is not None else [{"cardId": class_fallback_card, "form": "base"}] * 40
    dk = deck if deck is not None else [
        {"card": {"cardId": class_fallback_card, "form": "base"}, "atkOffset": 0, "defOffset": 0, "costMod": 0, "boosts": 0}
        for _ in range(30)
    ]
    return {
        "isSecond": is_second,
        "life": life,
        "maxLife": max_life,
        "pp": pp,
        "maxPp": max_pp,
        "turnCount": turn_count,
        "ep": ep,
        "sep": sep,
        "evolvedThisTurn": evolved_this_turn,
        "extraPpEarlyUsed": extra_early_used,
        "extraPpLateUsed": extra_late_used,
        "extraPpUsedThisTurn": extra_used_turn,
        "extraPpSpentThisTurn": extra_spent_turn,
        "combo": 0,
        "rally": rally,
        "graveyardCount": len(destroyed or []),
        "banishedCount": 0,
        "handCount": len(hand or []),
        "deckCount": len(dk),
        "initialDeck": init,
        "artifactKinds": artifact_kinds or [],
        "destroyedFollowers": destroyed or [],
        "publicSpent": public_spent or [],
        "board": board or [],
        "crests": crests or [],
        "hand": hand or [],
        "deck": dk,
    }


def _hand_item(cid: int, *, cost_mod: int = 0, temp_cost: int = 0, boosts: int = 0) -> dict:
    return {
        "card": {"cardId": cid, "form": "base"},
        "boosts": boosts,
        "costModifier": cost_mod,
        "tempCostDelta": temp_cost,
        "atkMod": 0,
        "defMod": 0,
        "kwMod": 0,
        "fused": False,
        "fusedThisTurn": False,
        "lastWordLost": False,
    }


def _follower(
    cid: int,
    *,
    atk: int = 2,
    max_def: int = 2,
    dmg: int = 0,
    keywords: int = 0,
    played_this_turn: bool = False,
    attacks_this_turn: int = 0,
    cant_attack: bool = False,
    temp_attack2: bool = False,
    temp_stealth: bool = False,
    is_evolved: bool = False,
    is_super_evolved: bool = False,
    abilities_lost: bool = False,
) -> dict:
    return {
        "type": "follower",
        "card": {"cardId": cid, "form": "base"},
        "attack": atk,
        "maxDefense": max_def,
        "damage": dmg,
        "keywords": keywords,
        "playedThisTurn": played_this_turn,
        "attacksThisTurn": attacks_this_turn,
        "cantAttack": cant_attack,
        "tempAtk": 0,
        "tempAttack2": temp_attack2,
        "tempStealth": temp_stealth,
        "isEvolved": is_evolved,
        "isSuperEvolved": is_super_evolved,
        "abilitiesLost": abilities_lost,
        "fused": False,
    }


def _amulet(cid: int, *, stack_count: int = 0, countdown=None, acted: bool = False, used: bool = False) -> dict:
    return {
        "type": "amulet",
        "card": {"cardId": cid, "form": "base"},
        "stackCount": stack_count,
        "countdown": countdown,
        "actedThisTurn": acted,
        "usedThisTurn": used,
    }


def _wrap_state(me: dict, opp: dict, *, seat: int, legal: list, seq: int = 10) -> dict:
    first = me if seat == 0 else opp
    second = opp if seat == 0 else me
    return {
        "gameId": "unit-test-game",
        "status": "playing",
        "phase": "playing",
        "seq": seq,
        "yourSeat": seat,
        "isYourTurn": True,
        "battle": {
            "first": first,
            "second": second,
            "current": seat,
            "totalTurns": _i_sum(me, opp),
            "turnLimit": 80,
            "winner": None,
            "isDraw": False,
            "isBothLose": False,
        },
        "legalActions": legal,
        "rulesVersion": 4,
    }


def _i_sum(me: dict, opp: dict) -> int:
    return int(me.get("turnCount") or 0) + int(opp.get("turnCount") or 0)


def _la(typ: str, mk=None, idx=None, cid=None, target=None, choices=None) -> dict:
    return {
        "actionType": typ,
        "moveKind": mk,
        "index": idx,
        "cardId": cid,
        "cardName": None,
        "target": target,
        "targetCardId": None,
        "targetCardName": None,
        "choices": choices,
        "label": f"{typ}:{mk}:{idx}",
    }


class TestArenaPimcFixes(unittest.TestCase):
    cat: ab.Catalog
    bridge: ap.PimcBridge

    @classmethod
    def setUpClass(cls) -> None:
        cls.cat = ab.Catalog.get()
        dev = torch.device("cpu")
        cls.bridge = ap.PimcBridge(str(MODEL_PATH), dev, threads=1, seed=20261215)

    def setUp(self) -> None:
        self.bridge.reset_game()

    # ① 后手 T3（3 PP + 额外 PP 可用）手牌有 4 费强卡，PIMC 选 use_extra_pp 后输出该 4 费卡 API payload
    def test_01_second_turn3_extra_pp_plays_4_cost(self) -> None:
        # 10001130 激震的歌利亚 (4费 4/5 守护)
        card_4 = 10001130
        me = _make_player(
            is_second=True, pp=3, max_pp=3, turn_count=3,
            hand=[_hand_item(card_4)],
            extra_early_used=False, extra_used_turn=False,
        )
        opp = _make_player(is_second=False, pp=3, max_pp=3, turn_count=3, life=20)
        legal = [
            _la("end_turn"),
            _la("move", "Play", idx=0, cid=card_4),
        ]
        state = _wrap_state(me, opp, seat=1, legal=legal, seq=7)
        spec = ap.build_live_spec(state, self.cat)
        self.assertTrue(spec["me"]["extra_pp_available"])

        dec = self.bridge.choose(state, self.cat, self.bridge.net, torch.device("cpu"))
        self.assertIsNotNone(dec)
        self.assertEqual(dec["actionType"], "move")
        self.assertEqual(dec["moveKind"], "Play")
        self.assertEqual(dec["index"], 0)
        self.assertEqual(dec["cardId"], card_4)

    # ② 本回合刚打出的疾驰随从（keywords=2）在 live_position 中 leader_attack==True 且 find_lethal 可算斩杀
    def test_02_storm_summoned_this_turn_lethal(self) -> None:
        # 10341110 侮蔑的肯定者 (2/2 无自带关键词)，通过位掩码 keywords=2 赋予疾驰
        cid = 10341110
        me = _make_player(
            is_second=False, pp=0, max_pp=5, turn_count=5,
            board=[_follower(cid, atk=5, max_def=5, keywords=2, played_this_turn=True)],
            hand=[],
        )
        opp = _make_player(is_second=True, pp=4, max_pp=4, turn_count=4, life=5)
        state = _wrap_state(
            me, opp, seat=0,
            legal=[_la("end_turn"), _la("move", "AttackLeader", idx=0, cid=cid)],
        )
        spec = ap.build_live_spec(state, self.cat)
        u = spec["me"]["board"][0]
        self.assertIn("疾驰", u["kw"])
        self.assertTrue(u["can_attack"])
        self.assertTrue(u["leader_attack"])

        g = swb_core.live_position(json.dumps(spec))
        lv = json.loads(swb_core.live_view(g, 0))
        self.assertTrue(lv["me"]["board"][0]["leader_attack"])
        found, _bound, enemy_hp = self.bridge.teacher.lethal_check(g)
        self.assertEqual(enemy_hp, 5)
        self.assertTrue(found)

    # ③ cantAttack=True / keywords&8192 不可攻击；二连击（keywords&2048，attacksThisTurn=1）仍可攻击
    def test_03_cant_attack_and_double_attack(self) -> None:
        cid = 10341110
        me = _make_player(
            is_second=False, pp=0, max_pp=6, turn_count=6,
            board=[
                _follower(cid, atk=3, max_def=3, cant_attack=True, played_this_turn=False),
                _follower(cid, atk=3, max_def=3, keywords=8192, played_this_turn=False),
                _follower(cid, atk=4, max_def=4, keywords=2048, played_this_turn=False, attacks_this_turn=1),
            ],
        )
        opp = _make_player(is_second=True, pp=5, max_pp=5, turn_count=5, life=20)
        state = _wrap_state(me, opp, seat=0, legal=[_la("end_turn")])
        spec = ap.build_live_spec(state, self.cat)
        b0, b1, b2 = spec["me"]["board"]
        self.assertFalse(b0["can_attack"])
        self.assertFalse(b0["leader_attack"])
        self.assertFalse(b1["can_attack"])
        self.assertFalse(b1["leader_attack"])
        self.assertTrue(b2["can_attack"])
        self.assertTrue(b2["leader_attack"])
        self.assertFalse(b2["attacked"])
        self.assertEqual(b2["attacks_remaining"], 1)

        g = swb_core.live_position(json.dumps(spec))
        lv = json.loads(swb_core.live_view(g, 0))
        lb0, lb1, lb2 = lv["me"]["board"]
        self.assertFalse(lb0["can_attack"])
        self.assertFalse(lb1["can_attack"])
        self.assertTrue(lb2["can_attack"])
        self.assertEqual(lb2["attacks_remaining"], 1)

    # ④ 残血 1/1 面对敌方大守护且无手牌时，PIMC 排第 1 的 end_turn 直接返回
    def test_04_end_turn_returned_directly_by_pimc(self) -> None:
        cid_small = 10341110
        cid_ward = 10001130
        me = _make_player(
            is_second=False, pp=0, max_pp=5, turn_count=5, life=20, ep=0, sep=0,
            board=[_follower(cid_small, atk=1, max_def=1, played_this_turn=False)],
            hand=[],
        )
        opp = _make_player(
            is_second=True, pp=5, max_pp=5, turn_count=5, life=20,
            board=[_follower(cid_ward, atk=4, max_def=8, keywords=1, played_this_turn=False)],
        )
        legal = [
            _la("end_turn"),
            _la("move", "Attack", idx=0, cid=cid_small, target=0),
        ]
        state = _wrap_state(me, opp, seat=0, legal=legal, seq=15)
        dec = self.bridge.choose(state, self.cat, self.bridge.net, torch.device("cpu"))
        self.assertIsNotNone(dec)
        self.assertEqual(dec["actionType"], "end_turn")
        self.assertEqual(dec["expectedSeq"], 15)

    # ⑤ costModifier=-1 的 5 费卡在 LiveSpec 中 cost == 4
    def test_05_hand_cost_absolute(self) -> None:
        # 10124110 雷维翁的迅雷·阿尔贝尔 (base cost = 5)
        cid5 = 10124110
        self.assertEqual(self.cat.base_cost(cid5), 5)
        me = _make_player(
            pp=4, max_pp=4, turn_count=4,
            hand=[_hand_item(cid5, cost_mod=-1), _hand_item(cid5, cost_mod=0)],
        )
        opp = _make_player(is_second=True, pp=3, max_pp=3, turn_count=3)
        state = _wrap_state(me, opp, seat=0, legal=[_la("end_turn")])
        spec = ap.build_live_spec(state, self.cat)
        self.assertEqual(spec["me"]["hand_info"][0]["cost"], 4)
        self.assertIsNone(spec["me"]["hand_info"][1]["cost"])

    # ⑥ 带抉择卡牌在 _pick 中逐步 step 正确提取 choose 选项
    def test_06_pick_steps_through_line_to_extract_choose(self) -> None:
        # 10954120: 5费 梦魇随从，fanfare 带 choose_one (2个模式选项: 0, 1)
        cid_choose = 10954120
        me = _make_player(
            is_second=False, pp=8, max_pp=8, turn_count=8,
            hand=[_hand_item(cid_choose)],
            class_fallback_card=cid_choose,
        )
        opp = _make_player(is_second=True, pp=7, max_pp=7, turn_count=7)
        hit = _la("move", "Play", idx=0, cid=cid_choose, choices=[0, 1])
        state = _wrap_state(me, opp, seat=0, legal=[_la("end_turn"), hit])
        spec = ap.build_live_spec(state, self.cat)
        g = swb_core.live_position(json.dumps(spec))
        legal_ids = g.legal_actions()
        play_aid = next(
            aid for aid in legal_ids
            if json.loads(swb_core.describe_action(g, aid)).get("type") == "play"
        )
        g2 = g.clone_game()
        g2.step(play_aid)
        choose_aids = [
            aid for aid in g2.legal_actions()
            if json.loads(swb_core.describe_action(g2, aid)).get("type") == "choose"
        ]
        self.assertGreaterEqual(len(choose_aids), 2)
        target_choose_aid = choose_aids[1]
        d_target = json.loads(swb_core.describe_action(g2, target_choose_aid))
        self.assertEqual(d_target["option_index"], 1)

        picked = self.bridge._pick(
            {"line": [play_aid, target_choose_aid]},
            g, hit, [0, 1], self.bridge.net, torch.device("cpu"), state, self.cat, aid=play_aid,
        )
        self.assertEqual(picked, 1)

    # ⑦ 兔子教日文纹章成功映射为有效 emblem_id 并通过 swb_core.live_position
    def test_07_lapin_jp_emblems_mapped_and_accepted(self) -> None:
        crests = [
            {"definition": "クレスト：不毛の証言", "countdown": 2, "stage": 0, "faith": 0, "usedThisTurn": False},
            {"definition": "クレスト：地害の三悪・ラピッドハット", "countdown": 1, "stage": 0, "faith": 0, "usedThisTurn": False},
            {"definition": "クレスト：希望の光彩・リテュエル", "countdown": 1, "stage": 0, "faith": 0, "usedThisTurn": False},
        ]
        me = _make_player(pp=6, max_pp=6, turn_count=6, crests=crests)
        opp = _make_player(is_second=True, pp=5, max_pp=5, turn_count=5)
        state = _wrap_state(me, opp, seat=0, legal=[_la("end_turn")])
        notes: list[str] = []
        spec = ap.build_live_spec(state, self.cat, notes)
        self.assertFalse(any(n.startswith("emblem_skip") for n in notes), f"unexpected emblem_skip: {notes}")
        got_ids = [e["id"] for e in spec["me"]["emblems"]]
        self.assertEqual(
            got_ids,
            ["fruitless_testimony", "lapinette_calamity_of_desolation", "zoe_dazzling_hope"],
        )
        g = swb_core.live_position(json.dumps(spec))
        lv = json.loads(swb_core.live_view(g, 0))
        self.assertEqual([e["id"] for e in lv["me"]["emblems"]], got_ids)

    # ⑧ 对手 publicSpent 与 destroyedFollowers 含同一随从时 revealed 不翻倍，且过滤衍生物
    def test_08_opp_revealed_dedup_and_no_tokens(self) -> None:
        cid_f = 10341110
        cid_token = 90061140  # 地害之兔 (is_collectible=False)
        me = _make_player(pp=5, max_pp=5, turn_count=5)
        opp = _make_player(
            is_second=True, pp=4, max_pp=4, turn_count=4,
            public_spent=[{"cardId": cid_f, "form": "base"}, {"cardId": cid_token, "form": "base"}],
            destroyed=[{"cardId": cid_f, "form": "base"}, {"cardId": cid_token, "form": "base"}],
            board=[_follower(cid_f), _follower(cid_token)],
        )
        state = _wrap_state(me, opp, seat=0, legal=[_la("end_turn")])
        spec = ap.build_live_spec(state, self.cat)
        # publicSpent=1, destroyed=1, board=1 -> max=1 (不翻倍成 2 或 3)，且过滤 90061140
        self.assertEqual(spec["opp"]["revealed"], [cid_f])
        # 同时检查 deck_list 已填入己方 initialDeck
        self.assertEqual(len(spec["me"]["deck_list"]), 40)

    # ⑨ 神域的物证 (stackCount=2) 与土之印护符 (stackCount=3) 严格区分 clue_count / earth_sigil_count
    def test_09_clue_vs_earth_sigil_in_live_and_obs(self) -> None:
        clue_cid = 90001210   # 神域的物证
        sigil_cid = 90031210  # 大地之魔片
        me = _make_player(
            pp=3, max_pp=3, turn_count=3,
            board=[
                _amulet(clue_cid, stack_count=2),
                _amulet(sigil_cid, stack_count=3, used=True),
            ],
        )
        opp = _make_player(is_second=True, pp=2, max_pp=2, turn_count=2)
        state = _wrap_state(me, opp, seat=0, legal=[_la("end_turn")])
        spec = ap.build_live_spec(state, self.cat)
        g = swb_core.live_position(json.dumps(spec))
        lv = json.loads(swb_core.live_view(g, 0))
        a_clue, a_sigil = lv["me"]["board"]
        self.assertEqual(a_clue["clue_count"], 2)
        self.assertEqual(a_clue["earth_sigil_count"], 0)
        self.assertEqual(a_sigil["earth_sigil_count"], 3)
        self.assertEqual(a_sigil["clue_count"], 0)
        self.assertTrue(a_sigil["activated"])

        obs = ab.battle_to_obs_v3(state, self.cat)
        self.assertEqual(int(obs[25]), 3)           # g[25] earth_sigils 仅计土之印
        self.assertEqual(int(obs[104 + 2]), 2)      # slot0 clue_count
        self.assertEqual(int(obs[104 + 11]), 0)     # slot0 earth_sigil_count
        self.assertEqual(int(obs[104 + 12 + 2]), 0) # slot1 clue_count
        self.assertEqual(int(obs[104 + 12 + 11]), 3)# slot1 earth_sigil_count

    # ⑩ battle_to_obs_v3：本回合打出并进化的普通随从 can_attack==1；二连击打过 1 下后 attacks_remaining==1
    def test_10_obs_v3_evolved_played_can_attack_and_attacks_remaining(self) -> None:
        cid = 10341110
        me = _make_player(
            pp=4, max_pp=4, turn_count=4,
            evolved_this_turn=True,
            board=[
                _follower(cid, atk=4, max_def=4, played_this_turn=True, is_evolved=True),
                _follower(cid, atk=2, max_def=2, keywords=2048, played_this_turn=False, attacks_this_turn=1),
                _follower(cid, atk=2, max_def=2, keywords=8192, played_this_turn=False),
            ],
        )
        opp = _make_player(is_second=True, pp=3, max_pp=3, turn_count=3)
        state = _wrap_state(me, opp, seat=0, legal=[_la("end_turn")])
        obs = ab.battle_to_obs_v3(state, self.cat)
        # g[23] bit1 (super_evolved_this_turn) 同步 evolvedThisTurn
        self.assertEqual(int(obs[23]) & 0b11, 0b11)
        # slot 0: 本回合打出+进化 -> can_attack=1, rush_only=1, can_face=0
        f0 = int(obs[104 + 7])
        self.assertEqual(f0 & 1, 1)
        self.assertEqual((f0 >> 1) & 1, 1)
        self.assertEqual((f0 >> 7) & 1, 0)
        # slot 1: 二连击已攻击 1 次 -> attacks_remaining == 1, can_attack == 1
        self.assertEqual(int(obs[104 + 12 + 7]) & 1, 1)
        self.assertEqual(int(obs[104 + 12 + 8]), 1)
        # slot 2: keywords & 8192 (无法攻击) -> can_attack == 0, attacks_remaining == 0
        self.assertEqual(int(obs[104 + 24 + 7]) & 1, 0)
        self.assertEqual(int(obs[104 + 24 + 8]), 0)

    # ⑪ cooperation (rally=10) + abilitiesLost + artifactKinds/entered + reset_game + HTTP 复用 + invalid_choices 次优降级
    def test_11_cooperation_silence_entered_and_stability(self) -> None:
        cid_ward = 10001130  # 自带守护
        cid_art = 90071210   # 未来核心（或任意造物/卡）
        me = _make_player(
            pp=5, max_pp=5, turn_count=5, rally=10,
            evolved_this_turn=True,
            artifact_kinds=[{"cardId": cid_art}, {"cardId": cid_art}],
            destroyed=[{"cardId": 10341110}],
            board=[_follower(cid_ward, atk=4, max_def=5, abilities_lost=True, keywords=0)],
        )
        opp = _make_player(is_second=True, pp=4, max_pp=4, turn_count=4)
        state = _wrap_state(me, opp, seat=0, legal=[_la("end_turn")])
        spec = ap.build_live_spec(state, self.cat)
        self.assertEqual(spec["me"]["cooperation"], 10)
        self.assertTrue(spec["me"]["super_evolved_this_turn"])
        self.assertTrue(spec["me"]["board"][0]["abilities_removed"])
        self.assertNotIn("守护", spec["me"]["board"][0]["kw"])
        self.assertEqual(spec["me"]["entered"].count(cid_art), 1)

        g = swb_core.live_position(json.dumps(spec))
        lv = json.loads(swb_core.live_view(g, 0))
        self.assertEqual(lv["me"]["cooperation"], 10)
        self.assertTrue(lv["me"]["board"][0]["abilities_removed"])
        self.assertNotIn("守护", lv["me"]["board"][0]["kw"])

        # reset_game 统计隔离验证
        self.bridge.choose(state, self.cat, self.bridge.net, torch.device("cpu"))
        self.assertGreaterEqual(self.bridge.game_stats()["hits"] + self.bridge.game_stats()["misses"], 1)
        self.bridge.reset_game(seed=999)
        gs = self.bridge.game_stats()
        self.assertEqual(gs["hits"], 0)
        self.assertEqual(gs["misses"], 0)
        self.assertEqual(gs["notes"], {})

        # ArenaClient 持久连接与断连自动重连验证
        if ab.requests is None:
            cli = ab.ArenaClient(base_url="https://example.invalid", timeout=18.0)
            self.assertEqual(cli.timeout, 18.0)
            fake_resp_ok = mock.MagicMock()
            fake_resp_ok.status = 200
            fake_resp_ok.will_close = False
            fake_resp_ok.getheader.return_value = "keep-alive"
            fake_resp_ok.read.return_value = b'{"ok": true}'

            conn1 = mock.MagicMock()
            conn1.getresponse.return_value = fake_resp_ok
            conn2 = mock.MagicMock()
            conn2.getresponse.return_value = fake_resp_ok
            with mock.patch.object(cli, "_new_conn", side_effect=[conn1, conn2]):
                self.assertEqual(cli.get("/api/ping"), {"ok": True})
                # 复用同一 conn1，触发一次 RemoteDisconnected 后自动重连 conn2 并成功
                conn1.request.side_effect = http.client.RemoteDisconnected("closed")
                self.assertEqual(cli.get("/api/ping"), {"ok": True})
            self.assertEqual(conn2.request.call_count, 1)

        # invalid_choices 优先 exclude 次优动作再 end_turn
        mock_cli = mock.MagicMock()
        a1 = {"expectedSeq": 1, "actionType": "move", "moveKind": "Play", "index": 0, "cardId": 10001130, "choices": [0]}
        a2 = {"expectedSeq": 1, "actionType": "move", "moveKind": "AttackLeader", "index": 0, "cardId": 10341110}
        mock_cli.post.side_effect = [
            ab.ArenaError(400, "invalid_choices", "bad1"),
            ab.ArenaError(400, "invalid_choices", "bad2"),
            ab.ArenaError(400, "invalid_choices", "bad3"),
            {"seq": 2, "status": "playing"},
        ]
        logs: list[dict] = []
        resp = ab._state_after_submit(
            mock_cli, "gid", a1,
            [{**a1, "choices": None}, {"expectedSeq": 1, "actionType": "end_turn"}],
            logs,
            fallback_fn=lambda excl: a2 if ab._sig(a1) in excl else a1,
        )
        self.assertEqual(resp, {"seq": 2, "status": "playing"})
        self.assertEqual(mock_cli.post.call_count, 4)
        self.assertEqual(mock_cli.post.call_args_list[3][0][1]["moveKind"], "AttackLeader")

    # ⑫ base_kw_api 不含 ability_keywords 条件词；固有屏障/潜行随从在 keywords=0 时正确通过 kw_removed 移除
    def test_12_base_kw_no_ability_keywords_and_kw_removed(self) -> None:
        # 10052120 多情的唤灵师: keywords=[], ability_keywords=['吸血'] -> base_kw_api 不含吸血
        self.assertEqual(self.cat.base_kw_api(10052120) & (1 << 4), 0)

        # 10403120 掌握天空命运的少女·露莉亚 (固有屏障), 10163120 禁密的天宫·罗纳维罗 (固有潜行)
        cid_barrier = 10403120
        cid_ambush = 10163120
        me = _make_player(
            pp=5, max_pp=5, turn_count=5,
            board=[
                _follower(cid_barrier, atk=3, max_def=3, keywords=0, played_this_turn=False),
                _follower(cid_ambush, atk=2, max_def=3, keywords=0, played_this_turn=False),
            ],
        )
        opp = _make_player(is_second=True, pp=4, max_pp=4, turn_count=4)
        state = _wrap_state(me, opp, seat=0, legal=[_la("end_turn")])
        spec = ap.build_live_spec(state, self.cat)
        u_bar, u_amb = spec["me"]["board"]
        self.assertIn("屏障", u_bar["kw_removed"])
        self.assertNotIn("屏障", u_bar["kw"])
        self.assertEqual(u_bar["barrier"], 0)
        self.assertIn("潜行", u_amb["kw_removed"])
        self.assertNotIn("潜行", u_amb["kw"])

        g = swb_core.live_position(json.dumps(spec))
        lv = json.loads(swb_core.live_view(g, 0))
        lb_bar, lb_amb = lv["me"]["board"]
        self.assertEqual(lb_bar["barrier"], 0)
        self.assertIn("屏障", lb_bar["kw_removed"])
        self.assertFalse(lb_amb["ambush"])
        self.assertIn("潜行", lb_amb["kw_removed"])

        obs = ab.battle_to_obs_v3(state, self.cat)
        self.assertEqual((int(obs[104 + 7]) >> 4) & 1, 0)       # barrier 己破
        self.assertEqual((int(obs[104 + 12 + 7]) >> 5) & 1, 0)  # ambush 己破


if __name__ == "__main__":
    unittest.main(verbosity=2)
