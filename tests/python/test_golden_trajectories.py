"""Golden seeded games on every kind of board: one game per configuration
of trajectories.py (map shapes of 24 to 216 land nodes, two to six players,
the base, extension and OpenHex rules, seats that leave), reduced to a digest
of its play (legal actions in order, the board, the players, observations and
masks at every decision) and a digest of the searches run along the way
(visits, the action chosen, tree sizes).

The digests were recorded with the board's buildings, roads and road networks
in std::map and std::set (5367621), before they moved into slot arrays and
bit masks: they pin that the engine plays, observes and searches as it did.

A change here means seeded results changed: only accept it on purpose.
"""

from __future__ import annotations

import pytest

pytest.importorskip("catanatron")

from trajectories import CONFIGS, digests  # noqa: E402

#: name -> (decisions, digest of the play, digest of the searches)
GOLDEN = {
    "base-2p": (
        950, "dc9612a34c231f58aa2f70c50f807e642afd05414fbc94d9e8405474560b2b2a",
        "f57c7aff284a933db5bcc9a5117941caf25fc6ce9a5d235ea8c653331191b594"),
    "base-3p": (
        1026, "4c5c5d3ad072be56f40a68739094310071544365fc4e3e5b09e38bbbcaad82af",
        "2fa54fd6c8cc7282f4033eed6eb9e8c380ae72dcebec14450493e7dbc8303038"),
    "base-4p": (
        934, "04e6e2066dafafacb918cfb4fd566ddca98ad1271b19de173301ca8ed382438f",
        "03f94fde9004d9ad2cce5e2c4b46ee80c8483162c378625f45ef1a2aac48283f"),
    "base-2p-openhex": (
        1780, "d4af58196beb997de6584bcdc2e71630d3d4d742f5882db400cb6bd05f517837",
        "09f929ec87b9ef942fc19f14c389d7df4ee2026957601512847a58bb60d13e72"),
    "base-4p-openhex-leave": (
        1115, "4e19c685124efb9e87be1be8d1e27e3f4c5aed5eae8277ae4473e1fb7011169d",
        "ce7c650bc57732bc27c0e26858b940f111718aeaf0d9c7a9bb5d80edc8a76028"),
    "base-3p-many-pieces": (
        1171, "c2c257bd7cc270145ab5b346da9869fd78845a5f608f61dff812b97a15d46546",
        "2fe4a9c7f6e6912b42840ac9801434f28011d27aee807ab365fc7cb36e9b3fb4"),
    "mini-2p": (
        1282, "dfd6a86290538e83a45ac4a074575f7b2be150823c5d3f69c5e586c429a6b638",
        "187bdb905083a4d26687ef10c1b81bab00975f08c77ca755479078d16662e913"),
    "tournament-3p-leave": (
        686, "a161e56246790abf62306d245a1f4d0d16c0579ff3bc8331d37c496fac38f5ea",
        "e06abbf58bdf5b2559beccf3967432eac2ff005486cee83375ff1cdde3da78c0"),
    "hexagon3-4p": (
        440, "148a66233e2912d7c540d235b5c3165b50283c76c90ec5e6fe6c3474f0dfb950",
        "faa1a5e453e0f78f10eb3d1a001ef2709d50393f3475cc31018368fbf0393286"),
    "hexagon3-6p-extension": (
        440, "06c948757d16c214d6658b8e30ff70afd9fad219e302aec443a063d3ffd0bb48",
        "32129fcbcf32931179712040e69575dd13540289163fb78528383737eeb50470"),
    "hexagon3-3p-many-pieces-openhex": (
        1467, "d184cd6090e45f73db831f72e67234be1cdd54bea0998bee28e2a981d518ff45",
        "ea3f81f40e68516875218523e2b01e26f4c1f4d72ffbfb369e31539349bd38ab"),
    "extension-5p": (
        2169, "bd879f39d7979540f1d30993458d74fc8c3604e61290f786b07b615aa2b50bbd",
        "2ab5eb1161f3314947ae815fa8bf917550103f56724d0dfb1a6ef3627723f3c7"),
    "extension-6p-openhex-leave": (
        486, "a865a30cc9f1ab9ccd2e432e045515105713b721ca301f91e46e7883f2b33351",
        "0b5285cfb0ffca45fbe21294779e1106bc5f00fc9d5dcdd5e2866a6e3d2d9266"),
    "rectangle-3p": (
        382, "76e03e5d86923bccb70659813ae80b4bf1af2eb22c4237fce33acd7302ce4c0d",
        "1f9cbf94fb27fefac7f9134ce8319bbc4588c2d717dcb4486c4eb7c1f75176f1"),
    "blob-2p-openhex": (
        525, "0766502372d46cd354617a5219dad441d4735e16ed215c7d4a1ee7f0e9cfa209",
        "0cce028e929e4b9750e8329739213518c94c239a716a78003c1cfaae3e38c40c"),
    "blob-4p": (
        1113, "5cef59b7b7e87bc5137d8fd7b75bdfe234c8548a08ea6f385a28255342149aad",
        "d2a656572dcc76b12c6c3f45d3161eaca3c0876437b749e8c9537928bc74a205"),
    "big_hexagon-5p": (
        1433, "24669fbdf2209687ebb38f103f8f3e7412b320ccb86b5ec69d86d420e43a751e",
        "8082914fee895b57e71d906840e644260466c9ca74daca262e1fa9b47ac829cd"),
    "strip-2p": (
        985, "261596100d0d452381929d1418e2acc906d05d58032a5e8fd9cd87c3cf80d74c",
        "40b26a2eb60095e556df6672c5eca3bf0fcde573cb5c6ea84049388707ece772"),
    "strip-6p-openhex": (
        2307, "c96cf32fb0ead47e86df0f7dc07eec34c937e1726a8783dd30cd0d1a6798fb4a",
        "9a7ec35813a0e9e7ecfa3bf3212f6f32f527a77c0c3d906e6fa633b7941052fe"),
    "lake-4p": (
        1372, "6a6ceb7075065ce0ab89192c35edd683509ac4802ae471493660b465ca785e86",
        "61a7ceb204ed2b7fb57dd21a7a035967c606da4dd19a9957719e683006c0bee5"),
    "islands-3p": (
        2306, "67e727d05161fa68a3ba1b46db1a25ff3812b4f3c179a19d05350f2dccda4b98",
        "3d61d12eedd158670ba35a49fa76d044c6437f216eb09524175f5e07182329eb"),
    "bare-2p": (
        1694, "6277d235dfa90e6488b39e473e1548d61c9e46ff898db48292a754feed9064e0",
        "6aab93d84a1ac3b7ee8616ae383423afc337743733eb485954d101b9e11ca2f2"),
    "hexagon4-4p": (
        969, "d1965c83b98f92b7d029f3d08fc965654d197d7b1c8cdfefdc00a870cd4daae1",
        "415ad6b5b8e019a6f0f8b4016ef4bf2f5d8f138d1c3d8db709ddce49fe5f4711"),
    "hexagon4-2p-many-pieces-openhex": (
        1989, "dd70eb6cbade656d875bd442d975379358934b8794cfd91a7bf020bc86698b3e",
        "8c8b8085214c79a7243419e5344b0da3e5452190e5f49dadc6bf0f55a6d574e6"),
    "hexagon5-6p-extension-leave": (
        1113, "48a13527b1b5d323c4c55209e17617e33747684f9a17a46bfb588915cd796aef",
        "b967ad74a55bfab4368ac374b61f46b1d137c212cf503cee0337664939fc9e8d"),
}


def test_every_configuration_is_pinned():
    assert list(GOLDEN) == list(CONFIGS)


@pytest.mark.parametrize("name", list(CONFIGS))
def test_a_seeded_game_plays_and_searches_identically(name):
    result = digests(1, [name])[name]
    assert (result["decisions"], result["trajectory"], result["search"]) == GOLDEN[name]
