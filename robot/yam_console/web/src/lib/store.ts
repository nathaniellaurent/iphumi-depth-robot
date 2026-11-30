import { create } from "zustand";
import type { Intent, View } from "./types";

type Link = "connecting" | "open" | "closed";

interface Store {
  view: View;
  link: Link;
  send: (intent: Intent) => void;
}

let socket: WebSocket | null = null;

export const useStore = create<Store>(() => ({
  view: {},
  link: "connecting",
  send: (intent) => {
    if (socket?.readyState === WebSocket.OPEN) socket.send(JSON.stringify(intent));
  },
}));

/** Connect to the console server and keep reconnecting; the server's view replaces or patches ours. */
export function connect(): void {
  const url = `${location.protocol === "https:" ? "wss" : "ws"}://${location.host}/ws`;
  const open = () => {
    useStore.setState({ link: "connecting" });
    socket = new WebSocket(url);
    socket.onopen = () => useStore.setState({ link: "open" });
    socket.onmessage = (e) => {
      const msg = JSON.parse(e.data);
      if (msg.type === "view") useStore.setState({ view: msg.view });
      else if (msg.type === "patch") useStore.setState((s) => ({ view: { ...s.view, ...msg.patch } }));
    };
    socket.onclose = () => {
      useStore.setState({ link: "closed" });
      setTimeout(open, 1000);
    };
  };
  open();
}
