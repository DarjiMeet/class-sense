import {
  Activity,
  ArrowDownToLine,
  ArrowUpFromLine,
  ChevronsDown,
  Footprints,
  Hand,
  MoveHorizontal,
  PartyPopper,
  Phone,
  Pointer,
  Smartphone,
  Users,
} from "lucide-react";

export const ACTIVITIES: Record<string, { label: string; Icon: typeof Hand }> =
  {
    hand_raised: { label: "Hand raised", Icon: Hand },
    head_down: { label: "Head down", Icon: ChevronsDown },
    pointing: { label: "Pointing", Icon: Pointer },
    // No longer detected; kept so older history entries still read well.
    phone_call: { label: "Phone call", Icon: Phone },
    waving: { label: "Waving", Icon: Hand },
    phone_use: { label: "Using a phone", Icon: Smartphone },
    walking: { label: "Walking", Icon: Footprints },
    clapping: { label: "Clapping", Icon: PartyPopper },
    head_shake: { label: "Head shake", Icon: MoveHorizontal },
    sitting_down: { label: "Sat down", Icon: ArrowDownToLine },
    standing_up: { label: "Stood up", Icon: ArrowUpFromLine },
    action: { label: "Action · experimental", Icon: Activity },
  };
export const activityLabel = (activity: string) =>
  ACTIVITIES[activity] ?? { label: activity, Icon: Activity };

export function Stat({
  icon: Icon,
  label,
  value,
  detail,
}: {
  icon: typeof Users;
  label: string;
  value: string;
  detail: string;
}) {
  return (
    <section className="stat-card">
      <div className="stat-top">
        <span>{label}</span>
        <Icon size={17} />
      </div>
      <strong>{value}</strong>
      <p>{detail}</p>
    </section>
  );
}
