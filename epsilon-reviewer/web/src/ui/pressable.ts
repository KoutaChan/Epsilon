import type { KeyboardEvent } from "react";

/** ボタンでない要素を、クリックと Enter・Space で押せるボタンにする属性。 */
export function pressable(press: () => void) {
  return {
    role: "button",
    tabIndex: 0,
    onClick: press,
    onKeyDown: (event: KeyboardEvent) => {
      if (event.key !== "Enter" && event.key !== " ") return;
      event.preventDefault();
      press();
    },
  };
}
