import { desktopOf, sendThrough } from "./bridge.ts";
import { createClient } from "./client.ts";
import { sendHttp } from "./http.ts";

const bridge = window.epsilonReviewer;

/** 画面全体で使うクライアント。デスクトップ版の画面には、preload の置いたブリッジがある。 */
export const client = bridge
  ? createClient(sendThrough(bridge), desktopOf(bridge))
  : createClient(sendHttp, null);
