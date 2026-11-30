// Connecting two browsers directly (WebRTC), with PeerJS doing the
// introductions. PeerJS's free public server only passes a few setup
// messages between the two ends; the video itself goes straight from one
// browser to the other (or through PeerJS's relay when a strict network
// blocks direct connections).

import Peer from 'peerjs';

const ID_PREFIX = 'holocall-';
const CONNECT_TIMEOUT_MS = 20000;

/** A short random room code, e.g. "k3x9q2mf". */
function roomCode() {
  const alphabet = 'abcdefghijkmnpqrstuvwxyz23456789'; // no look-alikes (l/1, o/0)
  let code = '';
  const random = crypto.getRandomValues(new Uint8Array(8));
  for (const byte of random) code += alphabet[byte % alphabet.length];
  return code;
}

function openPeer(id) {
  return new Promise((resolve, reject) => {
    const peer = id ? new Peer(id) : new Peer();
    const fail = (error) => reject(friendlyError(error));
    peer.once('open', () => {
      peer.off('error', fail);
      resolve(peer);
    });
    peer.once('error', fail);
  });
}

function friendlyError(error) {
  switch (error?.type) {
    case 'peer-unavailable':
      return new Error("That call isn't open anymore. Ask the other person to start a new one and send you the link.");
    case 'network':
    case 'server-error':
    case 'socket-error':
    case 'socket-closed':
      return new Error("Couldn't reach the connection service. Check your internet connection and try again.");
    case 'browser-incompatible':
      return new Error("This browser can't make video calls. Try a recent Chrome, Edge or Safari.");
    case 'unavailable-id':
      return new Error('That room code is taken. Try again.');
    default:
      return error instanceof Error ? error : new Error(String(error));
  }
}

// Ask for good quality: the depth half needs sharp edges, and the receiver
// rebuilds 3D from it. ~3 Mbps is comfortable on home Wi-Fi.
async function tuneSender(peerConnection) {
  for (const sender of peerConnection?.getSenders?.() ?? []) {
    if (sender.track?.kind !== 'video') continue;
    try {
      const parameters = sender.getParameters();
      parameters.encodings ??= [{}];
      if (!parameters.encodings.length) parameters.encodings.push({});
      parameters.encodings[0].maxBitrate = 3_000_000;
      parameters.degradationPreference = 'maintain-resolution';
      await sender.setParameters(parameters);
    } catch (error) {
      console.warn('[holocall] could not tune the video sender', error);
    }
  }
}

/**
 * One side of a two-person call: a media connection for the live video and
 * audio, plus a data connection for the room plate (see roomPlate.js).
 * Events (set as properties): onRemoteStream(stream), onRoom(plate), onPose({ tilt }), onEnded(), onError(error)
 */
export class Call {
  constructor(localStream) {
    this.localStream = localStream;
    this.peer = null;
    this.connection = null;
    this.remoteStream = null;
    this.data = null;
    this.latestRoom = null;
    this.latestPose = null;
    this.onRoom = null;
    this.onPose = null;
    this.onRemoteStream = null;
    this.onEnded = null;
    this.onError = null;
  }

  /** Open a room and wait for the other person. Returns the room code. */
  async host() {
    this.peer = await openPeer(ID_PREFIX + roomCode());
    this.#watchPeer();
    // Two-person calls: while someone's here, the room is taken. Once they've left, the same link
    // works again (for them, or someone else).
    this.peer.on('connection', (data) => {
      const busy = this.connection && this.data?.open && this.data.peer === this.connection.peer;
      if (busy) {
        data.close();
        return;
      }
      this.data?.close(); // left over from someone who's gone
      this.#useData(data);
    });
    this.peer.on('call', (connection) => {
      if (this.connection) {
        connection.close();
        return;
      }
      if (this.data && this.data.peer !== connection.peer) {
        this.data.close(); // left over from someone who's gone
        this.data = null;
      }
      this.remoteStream = null;
      connection.answer(this.localStream);
      this.#use(connection);
    });
    return this.peer.id.slice(ID_PREFIX.length);
  }

  /** Join the room with this code. */
  async join(code) {
    this.peer = await openPeer();
    this.#watchPeer();
    const connection = this.peer.call(ID_PREFIX + code, this.localStream);
    if (!connection) throw new Error("Couldn't start the call.");
    this.#use(connection);
    this.#useData(this.peer.connect(ID_PREFIX + code, { reliable: true }));
    await new Promise((resolve, reject) => {
      const timer = setTimeout(() => reject(new Error("The other person didn't pick up. Check that their call page is still open.")), CONNECT_TIMEOUT_MS);
      this.peer.once('error', (error) => {
        clearTimeout(timer);
        reject(friendlyError(error));
      });
      const done = this.onRemoteStream;
      this.onRemoteStream = (stream) => {
        clearTimeout(timer);
        this.onRemoteStream = done;
        done?.(stream);
        resolve();
      };
    });
  }

  /** Send how far your camera looks up at you ({ tilt } in radians), now or when the data connection opens. */
  sendPose(pose) {
    this.latestPose = pose;
    if (this.data?.open) this.data.send({ type: 'pose', ...pose });
  }

  /** Send your room plate to the other person (now, or as soon as the data connection opens). */
  sendRoom(plate) {
    this.latestRoom = plate;
    if (this.data?.open) this.data.send({ type: 'room', ...plate });
  }

  hangUp() {
    this.data?.close();
    this.connection?.close();
    this.peer?.destroy();
    this.connection = null;
  }

  #watchPeer() {
    // Losing the introduction service doesn't end a call that's already up; reconnect quietly.
    this.peer.on('disconnected', () => {
      if (!this.peer.destroyed) this.peer.reconnect();
    });
    this.peer.on('error', (error) => {
      if (error?.type === 'peer-unavailable') return; // reported by join()
      if (this.connection && ['network', 'server-error', 'socket-error', 'socket-closed'].includes(error?.type)) return;
      this.onError?.(friendlyError(error));
    });
  }

  #useData(data) {
    this.data = data;
    data.on('open', () => {
      if (this.latestRoom) data.send({ type: 'room', ...this.latestRoom });
      if (this.latestPose) data.send({ type: 'pose', ...this.latestPose });
    });
    data.on('data', (message) => {
      if (message?.type === 'room' && message.color) this.onRoom?.(message);
      if (message?.type === 'pose' && Number.isFinite(message.tilt)) this.onPose?.(message);
    });
    data.on('close', () => {
      if (this.data !== data) return;
      this.data = null;
      // They hung up (their side closes this first): end the call now, not when their video times out.
      const connection = this.connection;
      if (connection && connection.peer === data.peer) {
        this.connection = null;
        connection.close();
        this.onEnded?.();
      }
    });
    data.on('error', (error) => console.warn('[holocall] data connection', error));
  }

  #use(connection) {
    this.connection = connection;
    connection.on('stream', (stream) => {
      if (this.remoteStream === stream) return; // some browsers fire once per track
      this.remoteStream = stream;
      tuneSender(connection.peerConnection);
      this.onRemoteStream?.(stream);
    });
    connection.on('close', () => {
      if (this.connection !== connection) return;
      this.connection = null;
      this.onEnded?.();
    });
    connection.on('error', (error) => this.onError?.(friendlyError(error)));
    // Some browsers never fire 'close' when the other side vanishes; watch the connection itself.
    const pc = connection.peerConnection;
    pc?.addEventListener('connectionstatechange', () => {
      if (['failed', 'closed'].includes(pc.connectionState) && this.connection === connection) {
        this.connection = null;
        this.onEnded?.();
      }
    });
  }
}
