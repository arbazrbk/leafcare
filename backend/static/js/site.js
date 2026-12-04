/* LeafCare – code used on every page: mobile menu and flash messages */
(() => {
  const navToggle = document.getElementById("navToggle");
  const mainNav = document.getElementById("mainNav");
  if (navToggle && mainNav) {
    navToggle.addEventListener("click", () => {
      const open = mainNav.classList.toggle("open");
      navToggle.setAttribute("aria-expanded", open);
    });
    mainNav.addEventListener("click", (e) => {
      if (e.target.tagName === "A") {
        mainNav.classList.remove("open");
        navToggle.setAttribute("aria-expanded", "false");
      }
    });
  }

  // Messages like "Welcome back" fade away after a few seconds
  document.querySelectorAll(".flash").forEach((flash) => {
    setTimeout(() => flash.classList.add("flash-hide"), 4000);
    setTimeout(() => flash.remove(), 4600);
  });
})();
