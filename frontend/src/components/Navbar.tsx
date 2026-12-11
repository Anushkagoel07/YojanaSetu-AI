import React, { useState } from "react";
import { ArrowRight, Menu, X } from "lucide-react";
import { useLanguage } from "../context/LanguageContext";
import { AppRoute } from "../types/api";
import { BrandLogo } from "./BrandLogo";
import { LanguageSelector } from "./LanguageSelector";

interface NavbarProps {
  currentRoute: AppRoute;
  onNavigate: (route: AppRoute, sectionId?: string) => void;
}

export const Navbar: React.FC<NavbarProps> = ({
  currentRoute,
  onNavigate,
}) => {
  const { t } = useLanguage();
  const [mobileMenuOpen, setMobileMenuOpen] = useState(false);

  const handleNav = (route: AppRoute, sectionId?: string) => {
    setMobileMenuOpen(false);
    onNavigate(route, sectionId);
  };

  const navItems: Array<{
    id: string;
    label: string;
    route: AppRoute;
    sectionId?: string;
    active: boolean;
  }> = [
    {
      id: "home",
      label: t.nav.home,
      route: "home",
      active: currentRoute === "home",
    },
    {
      id: "schemes",
      label: t.nav.exploreSchemes,
      route: "schemes",
      active: currentRoute === "schemes",
    },
    {
      id: "how-it-works",
      label: t.nav.howItWorks,
      route: "how-it-works",
      sectionId: "how-it-works-section",
      active: currentRoute === "how-it-works",
    },
    {
      id: "about",
      label: t.nav.about,
      route: "about",
      active: currentRoute === "about",
    },
  ];

  return (
    <header className="sticky top-0 z-40 bg-white border-b border-civic-border shadow-sm">
      {/* Subtle Official Tricolor Service Strip */}
      <div className="tricolor-accent-bar w-full" aria-hidden="true" />

      {/* Civic Utility Bar */}
      <div className="bg-navy-950 text-white/90">
        <div className="mx-auto flex max-w-7xl items-center justify-between px-4 py-1.5 text-xs sm:px-6 lg:px-8">
          <p className="truncate font-medium tracking-wide">
            {t.brand.civicStrip}
          </p>
        </div>
      </div>

      {/* Main Navigation Bar */}
      <div className="mx-auto flex max-w-7xl items-center justify-between gap-4 px-4 py-3 sm:px-6 lg:px-8">
        {/* Brand Logo */}
        <button
          type="button"
          onClick={() => handleNav("home")}
          className="group focus-visible:rounded-md transition-opacity hover:opacity-90"
        >
          <BrandLogo variant="dark" showTagline />
        </button>

        {/* Desktop Links */}
        <nav
          aria-label="Primary Navigation"
          className="hidden lg:flex items-center gap-1"
        >
          {navItems.map((item) => (
            <button
              key={item.id}
              type="button"
              onClick={() => handleNav(item.route, item.sectionId)}
              className={`rounded-md px-3.5 py-2 text-sm font-medium transition-colors ${
                item.active
                  ? "bg-navy-50 text-navy-900 font-semibold"
                  : "text-civic-secondary hover:bg-civic-muted hover:text-navy-900"
              }`}
            >
              {item.label}
            </button>
          ))}
        </nav>

        {/* Desktop Actions: Language Selector + Get Started */}
        <div className="hidden lg:flex items-center gap-3">
          <LanguageSelector variant="segmented" />
          <button
            type="button"
            onClick={() => handleNav("assistant")}
            className={`civic-btn-saffron py-2 px-4 text-sm ${
              currentRoute === "assistant"
                ? "ring-2 ring-saffron-700 ring-offset-1"
                : ""
            }`}
          >
            <span>{t.nav.getStarted}</span>
            <ArrowRight
              className="h-4 w-4"
              strokeWidth={1.75}
              aria-hidden="true"
            />
          </button>
        </div>

        {/* Mobile Controls */}
        <div className="flex lg:hidden items-center gap-2">
          <LanguageSelector variant="compact" />
          <button
            type="button"
            onClick={() => setMobileMenuOpen((prev) => !prev)}
            aria-expanded={mobileMenuOpen}
            aria-label={mobileMenuOpen ? t.nav.closeMenu : t.nav.openMenu}
            className="inline-flex h-10 w-10 items-center justify-center rounded-md border border-civic-border bg-white text-navy-900 hover:bg-civic-muted"
          >
            {mobileMenuOpen ? (
              <X className="h-5 w-5" strokeWidth={1.75} aria-hidden="true" />
            ) : (
              <Menu className="h-5 w-5" strokeWidth={1.75} aria-hidden="true" />
            )}
          </button>
        </div>
      </div>

      {/* Mobile Navigation Drawer */}
      {mobileMenuOpen && (
        <div className="lg:hidden border-t border-civic-border bg-white px-4 py-4 shadow-elevated">
          <nav
            aria-label="Mobile Navigation"
            className="flex flex-col gap-1.5"
          >
            {navItems.map((item) => (
              <button
                key={item.id}
                type="button"
                onClick={() => handleNav(item.route, item.sectionId)}
                className={`w-full rounded-md px-3.5 py-3 text-left text-base font-medium transition-colors ${
                  item.active
                    ? "bg-navy-50 text-navy-900 font-semibold border-l-4 border-saffron-500"
                    : "text-civic-text hover:bg-civic-muted"
                }`}
              >
                {item.label}
              </button>
            ))}
            <div className="pt-2 mt-1 border-t border-civic-border">
              <button
                type="button"
                onClick={() => handleNav("assistant")}
                className="civic-btn-saffron w-full py-3 text-base"
              >
                <span>{t.nav.getStarted}</span>
                <ArrowRight
                  className="h-4 w-4"
                  strokeWidth={1.75}
                  aria-hidden="true"
                />
              </button>
            </div>
          </nav>
        </div>
      )}
    </header>
  );
};
