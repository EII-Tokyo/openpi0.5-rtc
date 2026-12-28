import { PilotIcon } from './PilotIcon'
import { useEffect, useRef, useState } from 'react'
import * as THREE from 'three'
import { OrbitControls } from 'three/examples/jsm/controls/OrbitControls.js'
import { STLLoader } from 'three/examples/jsm/loaders/STLLoader.js'
import { AppLanguage, translations } from '../i18n'
import URDFLoader from '../lib/loaders/URDFLoader.js'

const JOINT_NAMES = ['waist', 'shoulder', 'elbow', 'forearm_roll', 'wrist_angle', 'wrist_rotate', 'left_finger']
const DEFAULT_LEFT = [0.0, -0.96, 1.16, 1.57, 0.0, -1.57, 0.02239]
const DEFAULT_RIGHT = [0.0, -0.96, 1.16, 0.0, 0.0, 0.0, 0.02239]
const URDF_URL = '/robot/aloha_vx300s.urdf'

type Props = {
  latestAction: number[] | null
  qpos: number[] | null
  language: AppLanguage
}

export function RobotViewer({
  latestAction,
  qpos,
  language,
}: Props) {
  const t = translations[language]
  const reset = useRef<() => void>()
  const [unavailable, setUnavailable] = useState(false)
  const containerRef = useRef<HTMLDivElement | null>(null)
  const leftRobotRef = useRef<any>(null)
  const rightRobotRef = useRef<any>(null)

  useEffect(() => {
    if (!containerRef.current) return

    const container = containerRef.current
    const scene = new THREE.Scene()
    const floor = new THREE.GridHelper(2.5, 24, 0xb4c6dd, 0xdce6f4)
    const armMaterial = new THREE.MeshStandardMaterial({ color: 0x474d57, roughness: 0.82, metalness: 0.04 })
    const paintArms = (root: THREE.Object3D) => {
      root.traverse(object => {
        if (object instanceof THREE.Mesh) object.material = armMaterial
      })
    }
    const keyLight = new THREE.DirectionalLight(0xffffff, 1.65)
    keyLight.position.set(-2, 3, 2)
    scene.add(floor, keyLight, new THREE.HemisphereLight(0xffffff, 0xbac6d6, 1.35))

    const camera = new THREE.PerspectiveCamera(55, container.clientWidth / container.clientHeight, 0.01, 100)
    camera.position.set(0, 1.02, 1.75)

    let renderer: THREE.WebGLRenderer
    try { renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true }) }
    catch { setUnavailable(true); return }
    renderer.setPixelRatio(Math.min(devicePixelRatio, 2))
    renderer.setSize(container.clientWidth, container.clientHeight)
    container.appendChild(renderer.domElement)

    const controls = new OrbitControls(camera, renderer.domElement)
    controls.target.set(0, 0.32, 0)
    camera.lookAt(controls.target)
    controls.enableDamping = true
    controls.minDistance = 0.8
    controls.maxDistance = 3.5
    controls.saveState()
    reset.current = () => controls.reset()

    const loader = new URDFLoader()
    loader.loadMeshCb = (path: string, manager: any, done: (mesh: any) => void) => {
      const stl = new STLLoader(manager)
      const attach = (geometry: THREE.BufferGeometry) => {
        const mesh = new THREE.Mesh(geometry, armMaterial)
        done(mesh)
        // The URDF callback assigns the original material before returning.
        mesh.material = armMaterial
      }
      stl.load(
        path.trim(),
        (geometry) => {
          geometry.computeVertexNormals()
          attach(geometry)
        },
        undefined,
        () => attach(new THREE.BoxGeometry(0.04, 0.04, 0.04)),
      )
    }

    const mount = async () => {
      const leftRobot = await new Promise<any>((resolve, reject) => loader.load(URDF_URL, resolve, undefined, reject))
      const rightRobot = await new Promise<any>((resolve, reject) => loader.load(URDF_URL, resolve, undefined, reject))

      leftRobot.position.set(-0.475, 0, 0)
      leftRobot.rotation.x = -Math.PI / 2
      rightRobot.position.set(0.475, 0, 0)
      rightRobot.rotation.y = Math.PI
      rightRobot.rotation.x = Math.PI / 2
      scene.add(leftRobot)
      scene.add(rightRobot)
      paintArms(leftRobot)
      paintArms(rightRobot)
      leftRobotRef.current = leftRobot
      rightRobotRef.current = rightRobot
      applyArm(DEFAULT_LEFT, DEFAULT_RIGHT)
    }

    const applyArm = (leftValues: number[], rightValues: number[]) => {
      const apply = (robot: any, values: number[]) => {
        if (!robot) return
        JOINT_NAMES.forEach((jointName, index) => {
          if (robot.joints[jointName] && values[index] !== undefined) {
            robot.joints[jointName].setJointValue(values[index])
          }
        })
        robot.updateMatrixWorld(true)
      }
      apply(leftRobotRef.current, leftValues)
      apply(rightRobotRef.current, rightValues)
    }

    mount().catch(() => setUnavailable(true))

    let frame = 0
    const render = () => {
      frame = requestAnimationFrame(render)
      controls.update()
      renderer.render(scene, camera)
    }
    render()

    const onResize = () => {
      if (!containerRef.current) return
      camera.aspect = containerRef.current.clientWidth / containerRef.current.clientHeight
      // Keep both arms in view when the larger canvas is tall and narrow.
      camera.zoom = Math.min(1, camera.aspect)
      camera.updateProjectionMatrix()
      renderer.setSize(containerRef.current.clientWidth, containerRef.current.clientHeight)
    }
    window.addEventListener('resize', onResize)
    const resizeObserver = new ResizeObserver(onResize)
    resizeObserver.observe(container)

    ;(container as any).__applyArm = applyArm

    return () => {
      cancelAnimationFrame(frame)
      floor.dispose()

      armMaterial.dispose()
      resizeObserver.disconnect()
      window.removeEventListener('resize', onResize)
      controls.dispose()
      renderer.dispose()
      leftRobotRef.current = null
      rightRobotRef.current = null
      if (renderer.domElement.parentElement === container) {
        container.removeChild(renderer.domElement)
      }
    }
  }, [])

  useEffect(() => {
    const applyArm = (containerRef.current as any)?.__applyArm as ((left: number[], right: number[]) => void) | undefined
    if (!applyArm) return

    const source = latestAction && latestAction.length >= 14 ? latestAction : qpos && qpos.length >= 14 ? qpos : null
    if (!source) return

    const gripperToFinger = (value: number) => -0.02239 + Math.max(0, Math.min(1, value)) * (0.02239 - -0.02239)
    const left = source.slice(0, 6).concat(gripperToFinger(source[6]))
    const right = source.slice(7, 13).concat(gripperToFinger(source[13]))
    applyArm(left, right)
  }, [latestAction, qpos])

  return (
    <section className="panel robot-panel">
      <div className="panel-header">
        <h2><PilotIcon name="cube"/>{t.robotTitle}</h2>
        <button type="button" className="station-icon" title={language === 'ja' ? '視点をリセット' : 'Reset 3D view'}
          disabled={unavailable} onClick={() => reset.current?.()}><PilotIcon name="refresh"/></button>
      </div>
      <div ref={containerRef} className="robot-canvas">
        {unavailable && <span role="status">{language === 'ja' ? '3D 表示を利用できません' : '3D view unavailable'}</span>}
      </div>
    </section>
  )
}
