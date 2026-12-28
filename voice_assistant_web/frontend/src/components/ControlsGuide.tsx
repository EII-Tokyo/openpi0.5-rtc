import { useRef } from 'react'
import { PilotIcon } from './PilotIcon'

export function ControlsGuide({ ja }: { ja: boolean }) {
  const dialog = useRef<HTMLDialogElement>(null)
  const say = (en: string, jp: string) => (ja ? jp : en)
  const title = say('How the controls work', '操作ガイド')
  const explanations = [
    [
      say('Checkpoint', 'チェックポイント'),
      say(
        'The checkpoint is the loaded model. It determines which task button runs the policy. The number in the corner is the keyboard shortcut.',
        '使用中のモデルによって実行できるタスクが決まります。ボタンの隅の数字はショートカットキーです。',
      ),
    ],
    [
      say('Conditions and prompt', '推論条件とプロンプト'),
      say(
        'Choose Conditions to check or change the inputs. Pressing a task starts it immediately. Inspect shows the text the policy actually received.',
        '推論条件で入力を確認・変更します。タスクを押すとすぐに実行されます。詳細でモデルに渡されたテキストを確認できます。',
      ),
    ],
    [
      say('Voice commands', '音声指示'),
      say(
        'Voice can send robot commands directly. A pause in speech sends the audio. If the microphone is unavailable, use the buttons.',
        '音声指示でもロボットが動きます。無音になると自動送信されます。マイクが使えない場合はボタンで操作できます。',
      ),
    ],
    [
      say('Take over', '手動介入'),
      say(
        'Stops the policy. With a previous action and leader arms, the leaders move to match that action for handover. In follower-only mode this command only stops the policy.',
        '自動実行を停止します。直前の動作があればリーダーアームがその姿勢に移動し、手動介入の準備をします。フォロワーのみの場合は自動実行の停止だけを行います。',
      ),
    ],
    [
      say('Teleoperate', '遠隔操作'),
      say(
        'Moves the leader and follower arms to their starting positions for a separate session. The status below the buttons shows when the arms are ready.',
        'リーダーとフォロワーを初期位置に移動して、新たに遠隔操作を始めます。準備状態はボタンの下に表示されます。',
      ),
    ],
    [
      say('Home and sleep', 'ホーム復帰と退避'),
      say(
        'Selecting a Home target only changes the destination. Home moves the arms there. Sleep parks both arms. Use Home to wake them unless Sleep + Quit exits the runtime. Either action ends the current automatic recording segment.',
        '復帰先の選択だけではアームは動きません。ホーム復帰を押すと移動します。退避後はホーム復帰で再開できます。「退避して終了」の場合は制御プログラムも終了します。いずれも録画中の区間を終了します。',
      ),
    ],
  ]
  return (
    <>
      <button
        className="cc-help"
        type="button"
        title={title}
        aria-label={title}
        aria-haspopup="dialog"
        onClick={() => dialog.current?.showModal()}
      >
        <PilotIcon name="guide" />
      </button>
      <dialog className="cc-guide" ref={dialog} aria-labelledby="control-guide-title">
        <header>
          <h2 id="control-guide-title">{title}</h2>
          <button
            type="button"
            className="cc-help"
            aria-label={say('Close guide', '閉じる')}
            onClick={() => dialog.current?.close()}
          >
            <PilotIcon name="close" />
          </button>
        </header>
        <div className="cc-flow">
          <div>
            <span>{say('Task', 'タスク')}</span> + <span>{say('Conditions', '推論条件')}</span> →{' '}
            <b>{say('Prompt', 'プロンプト')}</b>
          </div>
          <div>
            <b>{say('Prompt', 'プロンプト')}</b> + {say('Cameras & joints', 'カメラ・関節情報')} →{' '}
            {say('Model', 'モデル')} → {say('Actions', '動作')}
          </div>
        </div>
        <dl>
          {explanations.map(([key, text]) => (
            <div key={key}>
              <dt>{key}</dt>
              <dd>{text}</dd>
            </div>
          ))}
        </dl>
      </dialog>
    </>
  )
}
